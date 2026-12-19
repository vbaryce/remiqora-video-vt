"""The engine's errors, shared by the ComfyUI server client (comfy.py) and our worker (worker.py)."""


class EngineError(Exception):
    pass


class Interrupted(EngineError):
    pass


class OutOfMemory(EngineError):
    """A scene did not fit in the video memory even after freeing what was in it (jobs.shoot, plan P4)."""
