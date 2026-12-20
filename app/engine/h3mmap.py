"""Read-only memory mapping of .safetensors weight files (plan P7 - no page file writes).

Why: with --disable-dynamic-vram (every memory profile) ComfyUI loads weights through safetensors' torch backend,
which maps the file copy-on-write and commits 2x the file's size at the first get_tensor, then the whole model is
copied into anonymous RAM (assign=False in the legacy loader). Anonymous RAM that does not fit is paged out to the
Windows page file: the SSD is written for every byte of the model. The core's own read-only path
(comfy.utils.load_safetensors: comfy_aimdo.model_mmap + torch.frombuffer on a non-writable buffer) works only with
dynamic VRAM, which crashed on H3's text encoder.

This module does the same with the standard library's mmap on ACCESS_READ: the pages are clean and file-backed (the
system drops them at will, nothing is written to the page file), the tensors share the mapping (no copy), and a file
is mapped once at a time (shared, the mapping is closed when the last tensor made from it is gone). It mirrors the
core's loader's attributes so the rest of ComfyUI treats these tensors as the core's own mmap tensors
(storage._comfy_source_path, tensor._remiqora_ro for h3worker's assign=True patch).

Only the parsing and the mapping live here (no torch at import: the tests use them without it); h3worker.py gives the
torch module to load_torch_file(). Anything unusual (unknown dtype, bad header, a device other than the CPU) raises
BadFile and the caller falls back to ComfyUI's own loader.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import threading
import warnings
import weakref

MAX_HEADER = 100 * 1024 * 1024   # safetensors' own limit
# safetensors dtype name -> (torch attribute, bytes per element)
DTYPES = {
    "F64": ("float64", 8), "F32": ("float32", 4), "F16": ("float16", 2), "BF16": ("bfloat16", 2),
    "I64": ("int64", 8), "I32": ("int32", 4), "I16": ("int16", 2), "I8": ("int8", 1),
    "U64": ("uint64", 8), "U32": ("uint32", 4), "U16": ("uint16", 2), "U8": ("uint8", 1),
    "BOOL": ("bool", 1), "F8_E4M3": ("float8_e4m3fn", 1), "F8_E5M2": ("float8_e5m2", 1),
    "F8_E8M0": ("float8_e8m0fnu", 1),
}


class BadFile(Exception):
    """Not a plain .safetensors this module can map read-only: use ComfyUI's own loader."""


class Entry:
    __slots__ = ("dtype", "shape", "start", "end")

    def __init__(self, dtype: str, shape: tuple[int, ...], start: int, end: int):
        self.dtype, self.shape, self.start, self.end = dtype, shape, start, end

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Entry({self.dtype!r}, {self.shape!r}, {self.start}, {self.end})"


def parse_header(mm) -> tuple[dict[str, Entry], dict, int]:
    """The safetensors header of an open, mapped file: (entries by tensor name with absolute byte offsets, __metadata__,
    data_start). Raises BadFile when the file isn't a valid safetensors this module can map."""
    size = len(mm)
    if size < 8:
        raise BadFile("file shorter than 8 bytes")
    (n,) = struct.unpack_from("<Q", mm, 0)
    if n == 0 or n > MAX_HEADER or 8 + n > size:
        raise BadFile(f"header size {n} (file {size})")
    try:
        header = json.loads(bytes(mm[8:8 + n]).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise BadFile(f"header is not JSON: {e}") from None
    if not isinstance(header, dict):
        raise BadFile("header is not an object")
    data_start = 8 + n
    data_len = size - data_start
    meta = header.get("__metadata__") or {}
    if not isinstance(meta, dict):
        meta = {}
    entries: dict[str, Entry] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise BadFile(f"bad entry {name!r}")
        dtype = info.get("dtype")
        if dtype not in DTYPES:
            raise BadFile(f"dtype {dtype!r} of {name!r}")
        shape = info.get("shape")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise BadFile(f"bad shape of {name!r}")
        offs = info.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2 or not all(isinstance(o, int) for o in offs):
            raise BadFile(f"bad offsets of {name!r}")
        start, end = offs
        count = 1
        for d in shape:
            count *= d
        if start < 0 or end < start or end > data_len or (end - start) != count * DTYPES[dtype][1]:
            raise BadFile(f"offsets of {name!r} don't fit its dtype/shape")
        entries[name] = Entry(dtype, tuple(shape), data_start + start, data_start + end)
    return entries, meta, data_start


class RoFile:
    """One .safetensors file mapped read-only, shared by the tensors made from it."""

    def __init__(self, path: str):
        self.path = path
        self.key = os.path.normcase(os.path.realpath(path))
        st = os.stat(path)
        self.size, self.mtime_ns = st.st_size, st.st_mtime_ns
        try:
            with open(path, "rb") as f:
                self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError) as e:
            raise BadFile(f"cannot map: {e}") from None
        try:
            self.entries, self.metadata, self._data_start = parse_header(self.mm)
        except BadFile:
            self.mm.close()
            raise
        self.live = 0    # one per tensor made from this mapping + the caller's hold during a load
        self.closed = False

    def hold(self) -> None:
        self.live += 1

    def drop(self) -> None:
        self.live -= 1
        if self.live <= 0:
            self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        _FILES.pop(self.key, None)
        mm, self.mm = self.mm, None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass   # a view is still exported: closed when it is gone


_FILES: dict[str, RoFile] = {}
_LOCK = threading.Lock()


def open_shared(path: str) -> RoFile:
    """The mapping of `path`, reused if that file is already mapped, else opened; the caller gets one hold (drop() it
    when done - every tensor takes its own hold)."""
    key = os.path.normcase(os.path.realpath(path))
    st = os.stat(path)
    with _LOCK:
        ro = _FILES.get(key)
        if ro is not None and not ro.closed and ro.size == st.st_size and ro.mtime_ns == st.st_mtime_ns:
            ro.hold()
            return ro
        if ro is not None:
            ro.close()
        ro = RoFile(path)
        _FILES[ro.key] = ro
        ro.hold()
        return ro


def mapped_files() -> list[str]:
    """The files mapped now (the tests check that a mapping closes when its tensors are gone)."""
    with _LOCK:
        return sorted(r.key for r in _FILES.values() if not r.closed)


def close_all() -> None:
    """Drop every mapping (the tests)."""
    with _LOCK:
        for ro in list(_FILES.values()):
            ro.close()
        _FILES.clear()


def load_torch_file(path: str, torch_module, return_metadata: bool = False):
    """Read-only mapping of a .safetensors file into CPU tensors (torch.frombuffer on a non-writable buffer, the way
    comfy.utils.load_safetensors does with comfy_aimdo.model_mmap). Returns the state dict, or (state dict, metadata)
    with return_metadata. Raises BadFile for anything unusual: the caller then uses ComfyUI's loader."""
    ro = open_shared(path)
    try:
        dtypes: dict[str, object] = {}
        for ent in ro.entries.values():
            if ent.dtype not in dtypes:
                dt = getattr(torch_module, DTYPES[ent.dtype][0], None)
                if dt is None:
                    raise BadFile(f"torch has no {DTYPES[ent.dtype][0]}")
                dtypes[ent.dtype] = dt
        sd: dict = {}
        for name, ent in ro.entries.items():
            dt = dtypes[ent.dtype]
            if ent.end <= ent.start:
                t = torch_module.empty(list(ent.shape), dtype=dt)
            else:
                mv = memoryview(ro.mm)[ent.start:ent.end]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")   # "The given buffer is not writable"
                    t = torch_module.frombuffer(mv, dtype=dt).view(list(ent.shape))
                storage = t.untyped_storage()
                try:
                    storage._remiqora_ro = True
                except (AttributeError, TypeError):
                    pass
                try:
                    t._remiqora_ro = True
                except (AttributeError, TypeError):
                    pass
                ro.hold()
                weakref.finalize(t, ro.drop)   # a tensor is surely weakref-able (a storage not always)
            sd[name] = t
        meta = dict(ro.metadata) if ro.metadata else {}
        return (sd, meta) if return_metadata else sd
    finally:
        ro.drop()   # the hold open_shared gave us; the tensors keep their own
