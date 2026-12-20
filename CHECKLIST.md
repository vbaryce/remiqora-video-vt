# Check-list d'optimisation — Remiqora Video (8 Go VRAM / 32 Go RAM)

Coche au fur et à mesure. Détail et justification de chaque point : [PLAN.md](PLAN.md).
Convention : `[x]` = fait et vérifié dans ce dépôt, `[ ]` = à faire.

---

## P0 — Pause entre générations + déchargement automatique (fait)

- [x] `app/pauses.py` : module de pause (`before_generation`, `ended`, `remaining`, `reset`, `choices`, `waited`).
- [x] Plage de choix : `0` (sans pause), `30 s` → `5 min` par pas de `30 s`, `5 min` → `10 min` par pas de `1 min`, `10 min` → `20 min` par pas de `2 min` (max 20 min).
- [x] `app/config.py` : `GEN_PAUSE_CHOICES`, `GEN_PAUSE` (`.env`, défaut 0, valeur invalide → 0).
- [x] `app/engine/comfy.py` : porte unique `Engine.run(..., generation=True)` — attend la pause avant la génération, arme la minuterie après ; couvre scènes, graphes, Labo, beat-clip, Krea/FLUX.2, facefix, v2v, cloud.
- [x] `app/jobs.py` : `current()` ; `encode_ahead` passe `generation=False` (pas de pause, ne lance pas la minuterie).
- [x] Déchargement pendant la pause : `COMFY.free()` puis arrêt du worker si RAM résiduelle > 35 % de la RAM totale ; relance automatique à la génération suivante.
- [x] Annulation propre pendant la pause (`asyncio.CancelledError`) ; « arrêter après la scène en cours » supprime la pause.
- [x] `app/settings.py` : clé `GEN_PAUSE` validée et persistée dans `data/settings.json`.
- [x] `app/models_page.py` : `app_settings()` expose `pause {value, choices, default, own}`.
- [x] UI Réglages → Général : carte « Pause entre générations » avec choix formatés.
- [x] UI barre d'état : « pause N s · modèles déchargés » + panneau.
- [x] UI écran Vidéo : compte à rebours dans l'étape « Modèle et encodeur » et sous la progression.
- [x] Textes RU/EN ajoutés (`settings.ts`, `status.ts`, `video.ts`).
- [x] `.env.example` documente `GEN_PAUSE`.
- [x] `tools/test_pauses.py` : choix, réglage, porte `Engine.run`, déchargement, annulation → **all ok**.
- [x] Non-régression : `tools/test_app_settings.py` → **all ok**.
- [x] Build frontend : `cd frontend && npm run build` → **OK**.
- [ ] Contrôle visuel dans l'application (carte Réglages, compte à rebours barre d'état / écran Vidéo) — non vu ici (pas de navigateur/GPU).
- [ ] Essai réel d'une série de 2 scènes avec pause 30 s : vérifier VRAM retombée pendant la pause et rechargement à la scène suivante.

## P1 — Profil mémoire 8 Go / 32 Go (fait)

- [x] Détection VRAM/RAM et mode : `app/memory.py::resolve()` — `auto` choisit `high` (≥ 12 Go ou pas de carte vue), `low` (6 à < 12 Go), `cpu` (< 6 Go) ; seuils `CPU_VRAM_BELOW = 6`, `LOW_VRAM_BELOW = 12`.
- [x] `VRAM_BUDGET_GB`, `OFFLOAD_MODE`, `WRITER_DEVICE` dans `config.py` (`.env`), `settings.py` (validés, persistés, remis à zéro par valeur vide ; `OFFLOAD_MODE` et `VRAM_BUDGET_GB` redémarrent le worker à chaud) et page Réglages → Général (carte « Profil mémoire » : détecté, mode, budget, sœur, options du worker, alerte pagefile).
- [x] Options du worker lues dans `comfy/cli_args.py` du cœur installé (cache par mtime) : seuls les flags que le cœur connaît sont passés, jamais de doublon ni deux flags du groupe exclusif (`--lowvram/--novram/--cpu/--highvram/--gpu-only`), `COMFY_ARGS` gagne toujours. `--disable-dynamic-vram` reste dans tous les profils (crash TE H3 du 2026-10-26 documenté) ; `low` ajoute `--lowvram` (encodeurs texte sur CPU, UNET par morceaux) ; `cpu` ajoute `--novram` (ou `--cpu` si le cœur ne le connaît pas) ; `--reserve-vram` = marge pour l'OS (1 Go si budget ≤ 12 Go, 1,5 Go au-delà), en `low` et `cpu` seulement.
- [x] `app/engine/h3worker.py` : cache `RAM_PRESSURE` réduit en `low`/`cpu` (5 % de la RAM, 4 Go max ; inactif 50 %) et gardé comme avant en `high` (10 %, 10 Go max) ; réserve de commit `max(2 Go, 8 % RAM)` (2,56 Go sur 32 Go) ; profil et arguments journalisés au démarrage.
- [x] Seuils adaptatifs : `memory.worker_ram_share(ram)` — 0,35 jusqu'à 36 Go, 0,5 au milieu, 0,55 à partir de 48 Go, 0,5 si inconnu — utilisé par `jobs._worker_bloated()` et `pauses._unload()`.
- [x] Dédupliqué : `jobs.worker_for(job, model)` porte l'arrêt du LLM, l'`ensure`, le redémarrage sur changement de dossiers / d'attention / de profil mémoire, la libération et le test `_worker_bloated` ; `jobs.engine()`, `picture.ready()` et `picture.edit()` passent par lui.
- [x] Sœur piloté par le profil : `WRITER_DEVICE` (`auto` → GPU en `high`, CPU en `low`/`cpu` ; `gpu`, `cpu`, `split:N`) → `-ngl` dans `app/llm/client.py::LlamaServer.start` (99 ou 0 ou N).
- [x] Pagefile documenté : `.env.example`, alerte dans les Réglages si le commit Windows a moins de 24 Go de fichier d'échange en profil `low`/`cpu`, rappel dans `tools/bench_memory.py` ; le wizard `desktop/` n'est pas modifié (P6).
- [x] `tools/bench_memory.py` : pic VRAM (nvidia-smi), pic RAM worker, RAM système et commit, durée par modèle (`--model`, `--all`), verdicts pic VRAM ≤ budget − réserve + 0,5 Go (7,5 Go sur 8 Go), RAM worker vs part de redémarrage, commit restant, écrit `data/bench_memory.json`.
- [x] `tools/test_memory.py` : 61 vérifications (profils 8/32 et 16/62, bornes, modes forcés, options worker, `core_flags`, seuils RAM, `_worker_bloated`, réglages et API, câblage des modules) → **all ok**. Non-régression : `test_pauses.py` **all ok**, `test_app_settings.py` **all ok**, `test_worker_crash.py` **failed: 0**, build frontend **OK**.
- [ ] Contrôle visuel de la carte « Profil mémoire » dans l'application (non vu ici : pas de navigateur/GPU).
- [ ] Critère réel : scène H3 brouillon 5 s 960×544 terminée sur 8 Go / 32 Go, pic VRAM ≤ 7,5 Go, pas d'OOM — à mesurer avec `tools/bench_memory.py` sur la machine cible (le cœur ComfyUI, les poids et le GPU ne sont pas dans cet environnement).
- [ ] `--disable-pinned-memory` : non activé par défaut, à tester en `low` via `COMFY_ARGS` (reste en P2).

## P2 — Déchargement hybride GPU / CPU explicite (partie déchargement faite)

- [x] `TEXT_ENCODER_DEVICE` (`auto` | `gpu` | `cpu`) dans `config.py`, `settings.py` (groupe `PROFILE`), la carte « Profil mémoire » des Réglages et `.env.example` ; `memory.resolve()` rend `text_encoder_device` : `cpu` en `low`/`cpu`, `"default"` en `high` (forçable).
- [x] `app/engine/graphs.py::text_encoder` (H3, LTX 2.5, WAN, Krea 2, FLUX.2) et `other_graphs.py::_ltx23_loaders` : `device` = `memory.text_encoder_device()` (`cpu` en mode low). Valeurs confirmées dans le cœur épinglé (`CLIPLoader`, `LTXAVTextEncoderLoader` : `["default", "cpu"]`).
- [x] Libération après `encode_ahead` : nœud maison `RemiqoraUnload` (`h3nodes.py`) après le dernier `RemiqoraKeep` dans le graphe de `jobs.ahead_graph()` — `mm.unload_all_models()` + `soft_empty_cache()` en gardant `STORE` ; `RemiqoraKeep` rend son conditioning pour le lien ; `jobs.encode_ahead()` met `COMFY.warm = False` après succès.
- [x] `app/llm/client.py::LlamaServer.start` : `-ngl` selon `WRITER_DEVICE` (`auto` → 0 en `low`/`cpu`, 99 en `high` ; `cpu` → 0 ; `split:N` → N ; `gpu` → 99) — fait au lot P1.
- [x] Garde-fou avant chargement : `memory.load_check()` (commit : `2 × plus gros fichier + max(2 Go, 8 % RAM)` ; VRAM : `high` → `min(need, budget/2) + réserve`, `low` → `réserve + 0,5 Go`, `cpu` → `réserve`) + `jobs._guard_load()` appelé par `jobs.worker_for()` quand le worker n'est pas chaud : `free()` d'abord si besoin, puis message clair (Go requis / libres, pagefile, `low_ram()`).
- [x] `tools/test_hybrid.py` : device de l'encodeur (profils, forcé, graphes), graphe du passage avec un seul `RemiqoraUnload`, `STORE` préservé, `load_check` (8/32, 16/62, cpu, cas limites), `_guard_load` (refus commit/VRAM, libération puis passage), réglage et API, câblage, textes RU/EN → **all ok**. Non-régression : `test_memory.py`, `test_pauses.py`, `test_app_settings.py`, `test_worker_crash.py` OK ; build frontend OK.
- [ ] Contrôle visuel du sélecteur « Энкодер текста » dans les Réglages (non vu ici : pas de navigateur/GPU).
- [x] Contexte LLM 8192 pour l'écrivain CPU (`memory.resolve()["writer_ctx"]`, plafonné à `CPU_WRITER_CTX = 8192` quand `-ngl 0`, `LLM_CTX` intact pour l'écrivain GPU) ; `memory.writer_args()` ajoute `-ctk q8_0 -ctv q8_0 -fa on` et `--no-mmap` si la RAM connue fait ≥ 24 Go (ou inconnue) ; `LlamaServer.start` passe `-c <writer_ctx> -ngl <ngl> *writer_args()`. VAE et Audio VAE restent sur le GPU (aucun `device` forcé sur leurs nœuds).
- [x] `LLM_KEEP_ALIVE` (0–3600 s, défaut 0 ; `.env`, `settings.py` groupe `NUMBERS`, carte « Сценарист » des Réglages RU/EN) : `Writer.hold()` garde `llama-server` vivant après le job (minuteur annulé par `Writer.stop()`, donc par `jobs.worker_for`, un changement de modèle, les réglages ou la fermeture) ; une session du même modèle réutilise le serveur déjà lancé.
- [x] Simultanéité contrôlée : `memory.writer_parallel(prof, ram, unet_gb, encode)` = vrai seulement si écrivain CPU (`writer_ngl == 0`), aucun `encode_ahead` en cours (`jobs.encoding_ahead()`), RAM libre > plus gros fichier de poids + 6 Go (`PARALLEL_HEADROOM_GB`). `llm.session` saute `COMFY.free()` et `jobs.worker_for` saute `llm.SERVER.stop()` dans ce cas ; sinon exclusion comme avant.
- [x] `tools/test_p2llm.py` : contexte/options de l'écrivain, commande réelle passée à `llama-server` (faux processus), `writer_parallel`, session (libération / conservation, keep-alive), minuteur, `worker_for`, réglage `LLM_KEEP_ALIVE`, drapeau `encode_ahead`, P3 (STORE, `finish`, timeout 5 s), câblage et textes RU/EN → **all ok**. Non-régression : `test_hybrid.py`, `test_memory.py`, `test_pauses.py`, `test_app_settings.py`, `test_worker_crash.py` OK ; build frontend OK.
- [ ] Garder VAE + Audio VAE sur GPU (déjà le cas : aucun device forcé) ; quantifier les petits modèles (FLUX.2, Krea 2, WAN) — choix de fichiers de poids à mesurer sur la vraie machine 8 Go, pas de code à faire ici.
- [ ] Contrôle visuel du sélecteur « Держать сценариста в памяти » dans les Réglages (non vu ici : pas de navigateur).
- [ ] Critère réel : storyboard + scène H3 sans dépasser 8 Go de VRAM ; mesures avant/après consignées — à faire avec `tools/bench_memory.py` sur la machine 8 Go / 32 Go (cœur ComfyUI, poids et GPU absents de cet environnement).

## P3 — Pipeline et recouvrement (fait)

- [x] `app/render.py::finish` : `pauses._unload()` (`COMFY.free()` + arrêt du worker s'il garde encore la RAM) avant le montage, la musique, RTX Video et RIFE.
- [x] `h3nodes.STORE` conservé par le `free` du worker (`h3worker.py` n'appelle plus `STORE.clear()`) : les conditionnements de `encode_ahead` survivent à une pause ou à une bascule de modèle ; `RemiqoraH3Cond` ré-encode si le worker a redémarré (STORE perdu).
- [x] `Worker.stop()` : attente d'arrêt 10 s → 5 s.
- [x] Regroupement par modèle vérifié : `facefix.make_many` fait tous les ancres Krea 2 puis tous les morceaux LTX 2.3 ; `beat_clip` images Krea 2 seules puis scènes du même modèle vidéo ; `actors` Krea 2 seule ; le storyboard passe par `render.shoot_order`. Aucune modification nécessaire.
- [x] Worker chaud entre deux jobs en file : rien ne l'arrête à la fin d'un job en local (seuls `GEN_PAUSE`, `jobs.worker_for` sur bascule/gonflement, les réglages et la fermeture l'arrêtent) — comportement déjà en place, vérifié dans le code.
- [x] `app/render.py::run` : `lips_of`, `checks.check_clip`, `voice.measured` lancés dans des fils en arrière-plan pendant la génération de la scène suivante (`begin` / `settle`, une scène « pending ») ; décision de retake différée après le tour suivant. Retakes préservés (relance du shoot puis de ses checks) ; une continuation dont la source est la scène pending la résout d'abord (checks + retakes) pour partir du dernier cadre retenu ; `stop_after` résout la scène pending puis marque le reste « skipped » ; `finish` de `run` annule les tâches restantes.
- [x] `app/render.py` : `add_silence` différé — `shoot_scene(..., defer_silence=True)` ne pose plus la piste muette (modèles sans son, WAN) ; `render.emit_silence` démarre `add_silence` dans un fil après le lancement de la génération suivante, et chaque retake d'un modèle sans son reçoit aussi sa piste ; les checks d'une scène attendent la fin de sa piste muette (`after`), sans bloquer le GPU.
- [x] `tools/test_pipeline.py` : sans GPU (faux `shoot_scene`, checks, `lips_of`, `voice.measured`, `add_silence`) — recouvrement check/lips/voix avec la scène suivante, retake décidé après la scène suivante et conservé, continuation qui attend le retake de sa source et démarre du bon PNG, `add_silence` (wan5b) lancé après la génération suivante et attendu par les checks, retake WAN avec sa propre piste muette, `stop_after` → **all ok**.
- [ ] Critère réel : les checks et l'audio ne bloquent plus le GPU ; RTX/RIFE ne tournent plus avec les modèles chargés — vérifié par tests sans GPU, reste à confirmer sur la machine 8 Go / 32 Go (pas de GPU, de cœur ComfyUI ni de poids ici).

## P4 — Robustesse mémoire et mesures (code fait ; mesure réelle à faire)

- [x] Journaliser par scène (`timings.py`) : `data/scene_log.jsonl` (dernières 500 lignes) — durée, pics VRAM (`watch_peaks`, nvidia-smi) et RAM du worker, profil mémoire (`mode`), froid/chaud, modèle, qualité, taille, job, retries, `ok` / `error` pour un échec. `timings.record` garde `timings.json` pour les estimations et ajoute la ligne au journal.
- [x] Cascade OOM : `jobs.shoot` reconnaît les messages d'OOM (CUDA, torch, allocation, fichier d'échange) → `COMFY.free()` (et redémarrage du worker s'il garde RAM/VRAM) → même scène une fois de plus → `OutOfMemory` (sous-classe d'`EngineError`). `render.shoot_scene` (et une scène du Labo, `jobs._run_scene`) refait alors une scène `final` en brouillon (taille brouillon, sa propre clé de cache) ; si le brouillon ne tient pas non plus, message clair RU/EN (ce qui manque, quoi fermer ou changer, rappel pagefile/RAM).
- [x] Redémarrage proactif du worker (`memory.worker_stale`, `memory.vram_low`, `jobs._stale_reason`) : avant chaque scène, un worker froid (après `free()`, une pause, le passage d'encodage) qui tient encore plus que sa part de RAM ou de la VRAM après déchargement est redémarré ; en profil `low`/`cpu`, un worker chaud dont la carte a moins de 5 % de libre est libéré et redémarré une fois par processus (`Worker.reclaimed`) ; `pauses._unload` et la bascule de modèle utilisent le même test. Profil `high` inchangé.
- [x] `tools/test_p4.py` : journal (ligne, rétention, pics), pics échantillonnés, OOM (free+retry, échec clair, worker résiduel), brouillon `render.shoot_scene` et Labo, redémarrages proactifs (RAM, VRAM, carte pleine en `low`, une fois par processus, `high` inchangé), pause → **all ok**.
- [x] Panneau mémoire (barre d'état) : ligne « Память с подкачкой » (commit Windows) + fichier d'échange, lue depuis `/api/system` (`commit`, `sysinfo.commit()`).
- [ ] Critère réel : sur la machine 8 Go / 32 Go, un OOM se résout par la cascade ou affiche le message clair, et le redémarrage proactif évite les OOM par fragmentation — vérifié par tests sans GPU seulement (pas de GPU, de cœur ComfyUI ni de poids ici).

## P5 — Scheduler de pauses avancé — code fait

- [x] Vérifier qu'une scène en cache ne déclenche ni pause ni déchargement (`render.shoot_scene` rend la scène du disque avant le moteur ; `tools/test_p5.py`, avec `GEN_PAUSE` actif).
- [x] Option « pas de déchargement si la scène suivante est en cache » : c'est le même chemin (retour `cached: True` avant `on_start`/`jobs.shoot`) ; le temps de cache écoulé réduit la pause restante.
- [x] Pause manuelle depuis la barre d'état (`POST /api/pause {seconds}` : 15/30/60 min, 0 annule ; `POST /api/pause/skip`) et bouton « Пропустить паузу » (`POST /api/jobs/{id}/skip-pause`, `pauses.skip`).
- [x] Fenêtres horaires de pause : `PAUSE_FROM` / `PAUSE_TO` (HH:MM local, vide = off, traverse minuit), réglage dans `settings.py`, carte Pause des Réglages, `.env.example`, `/api/system` (`pause`).
- [x] `tools/test_p5.py` et non-régression (`test_pauses.py`, `test_p4.py`, `test_app_settings.py`…) → **all ok**.

## P6 — Application desktop compilée

- [x] Vérifier que `desktop/` embarque le nouveau build frontend (carte Pause + barre d'état) : `frontend/dist` est dans `KEEP` de `desktop/scripts/prepare-resources.js`.
- [x] Intégrer les profils mémoire P1/P2 dans l'assistant d'installation : `desktop/src/bootstrap/checks.js` (`os.totalmem()`, ligne `ram`, avertissement sous 32 Go), `desktop/renderer/app.js` (`checkRow`), textes RU/EN dans `desktop/renderer/i18n.js` (profil `low`, pagefile 24–32 Go).
- [ ] Portabilité Linux/macOS si nécessaire : `psutil` pour RAM/processus, équivalent Job Object, `os.startfile` → `xdg-open`/`open`, chemins sans `.exe`.
- [ ] Signer l'installeur (SmartScreen) et activer les mises à jour.
- [x] Documenter `GEN_PAUSE` et les nouveaux réglages dans l'aide intégrée (`help.ts`, `help.en.b.ts`), `.env.example`, `README.md`, `README.ru.md`.
- [ ] Critère : `cd desktop && npm run dist` produit un installeur testé sur une machine 8 Go / 32 Go — non faisable ici (pas de Windows ni de GPU).

---

## Commandes de vérification

```bash
# environnement Python (une fois)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# tests ciblés
.venv/bin/python tools/test_pauses.py
.venv/bin/python tools/test_app_settings.py
.venv/bin/python tools/test_hybrid.py
.venv/bin/python tools/test_memory.py
.venv/bin/python tools/test_p2llm.py
.venv/bin/python tools/test_pipeline.py
.venv/bin/python tools/test_p4.py
.venv/bin/python tools/test_p5.py
.venv/bin/python tools/test_worker_crash.py

# build interface (vue-tsc + vite)
cd frontend && npm ci && npm run build
```

---

## Lot P7 — anti-usure SSD (page file) — implémenté, mesuré sur le PC réel (RTX 3070 8 Go / 32 Go, 2026-12-20)

Fait et vérifié ici (sans GPU ni Windows) :

- [x] `app/diskio.py` : compteurs d'E/S disque, page file, RAM, VRAM, température, steps/s ; CSV 1 ligne/s dans `data\io\YYYYMMDD.csv` ; résumé dans le journal des scènes ; garde-fou page file (`PAGEFILE_GUARD_GB`).
- [x] `app/engine/h3mmap.py` + `h3worker.py` : `.safetensors` mappés en lecture seule (`mmap.ACCESS_READ`) et assignés (`assign=True`) en `low`/`cpu` (`WEIGHTS_MMAP=auto`) ; repli sur le chargeur du cœur ; `high` inchangé.
- [x] `--disable-pinned-memory` passé par les profils `low`/`cpu` ; `--no-mmap` retiré de l'écrivain CPU.
- [x] 2026-12-20, mesuré sur le PC réel (installation `H:` liée au worktree, H3 brouillon 5 s) : page file lu par `NtQuerySystemInformation` (plus de `commit − RAM`) ; encodeur texte et VAE aussi en `assign=True` ; `RemiqoraUnload` libère aussi le CPU (`mm.free_memory(1e30, cpu)` : `unload_all_models()` du cœur ne parcourt que les GPU) et le worker vide le cache de l'exécuteur après une passe encodeur (l'objet CLIP en cache gardait l'encodeur vivant) ; `MIMALLOC_PURGE_DELAY=0` / `MIMALLOC_PURGE_DECOMMITS=1` dans le worker (la mémoire torch libérée revient au système) ; `process_ram` = mémoire privée seule.
- [x] Mesure réelle avant / après : avant +2,06 Go de page file et pic commit 63,8 Go (745,7 s) ; après : page file plat à 4,84–4,86 Go pendant les 8 étapes, +0,49 Go au total (une fois, au décodage VAE), pic commit 50,2 / 70,4 Go, worker écrit 4,8 Mo, pic VRAM 6,8 Go, 857,3 s, garde-fou 1 Go actif non déclenché.
- [x] Passe encodeur par scène (`jobs._encode_scene_ahead`) pour une scène H3 seule / un retake ; `KEPT` vidé à l'arrêt du worker ; `--disable-pinned-memory` et `VAEDecodeTiled` (H3, WAN) en `low`/`cpu`.
- [x] Tests auto : `tools/test_diskio.py` (nouveau), `test_memory.py`, `test_hybrid.py`, `test_p2llm.py`, `test_p4.py` mis à jour — tous `all ok`.
- [x] `tools/bench_memory.py` : octets écrits, page file (pic, croissance), température, `data\bench_memory.csv`, cibles avant/après.
- [x] Aide RU/EN, réglages, `.env.example`, README, AGENTS.md, PLAN.md mis à jour ; frontend et installeur Windows reconstruits.

Validé sur le PC réel de l'utilisateur (Windows, RTX 3070 8 Go / 32 Go, 2026-12-20, installation `H:` liée au worktree) :

- [x] `tools\test_diskio.py` et les autres tests auto (`test_memory`, `test_p4`, `test_hybrid`, `test_p2llm`) : `all ok`.
- [x] Une scène H3 brouillon en `low` : `data\io\20261220.csv` — `written_bytes` final 4,8 Mo (mp4 2,2 Mo + journaux), `pagefile_used_gb` plat à 4,84–4,86 Go pendant les 8 étapes puis 5,37 Go (+0,49 Go) au décodage VAE ; `data\h3worker.log` montre `weights mmap read-only + assign (UNET, text encoder, VAE)` et aucune ligne `ro mmap: ... ComfyUI's loader` ; l'encodeur (14,6 Go) est déchargé avant l'UNET (`[remiqora] models unloaded after the pass ahead`).
- [x] `tools\bench_memory.py --model h3 --quality draft --seconds 5` avant/après : chiffres ci-dessus (et `data\scene_log.jsonl` : `written_mb` 4.8, `pagefile_peak_gb` 5.37, `pagefile_growth_gb` 0.5).

Reste à vérifier :

- [ ] Scène seule, retake, continuation, Ref2VA, LTX 2.5 / 2.3, WAN, Krea 2, FLUX.2 : pas encore réessayés après le correctif du 2026-12-20 ; sinon `WEIGHTS_MMAP=off` / `TILED_DECODE=off` et rapporter.
- [ ] Profil `high` (16 Go / 62 Go) : comportement identique à avant.
- [ ] Ensuite seulement : push Git + release GitHub (commit local fait), puis essai éventuel d'un page file plus petit côté Windows (jamais par l'application).
