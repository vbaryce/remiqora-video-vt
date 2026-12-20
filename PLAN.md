# Plan d'optimisation — Remiqora Video sur 8 Go de VRAM + 32 Go de RAM

> Analyse du dépôt `vbaryce/remiqora-video-vt` (branche `master`, v0.4.0) et plan concret pour :
> 1. faire tourner la génération sur une carte **8 Go** avec **32 Go de RAM** (au lieu de la cible actuelle 16 Go / 62 Go) ;
> 2. mieux gérer le **déchargement / chargement** des modèles (GPU ↔ CPU, séquentiel → partiellement simultané) ;
> 3. ajouter une **pause automatique entre générations** avec déchargement des modèles (réalisé, voir §5) ;
> 4. préparer la **compilation en application desktop autonome** (Electron + `electron-builder`, déjà en place dans `desktop/`).
>
> La liste de contrôle actionnable est dans [CHECKLIST.md](CHECKLIST.md).

---

## 1. Résumé exécutif

Remiqora Video est un studio vidéo local : un serveur **FastAPI** (`app/`), une page **Vue 3** (`frontend/`), un wrapper **Electron** (`desktop/`) et un **worker Python** (`app/engine/h3worker.py`) qui utilise le cœur de **ComfyUI comme bibliothèque** (sans serveur ComfyUI). Tous les modèles (H3, LTX 2.5/2.3, WAN 2.2 5B, Krea 2, FLUX.2 Klein) tournent dans ce **même processus worker**, et l'écrivain (LLM) tourne dans un **llama-server** lancé pour chaque tâche LLM puis arrêté.

Le dépôt est pensé et réglé pour **16 Go de VRAM** :

- le README cible explicitement « NVIDIA RTX GPU with 16 GB », « LTX peaks at 15.7 GB » ;
- le worker est bloqué sur `-ngl 99` (toutes les couches du LLM sur le GPU) ;
- `--disable-dynamic-vram` est forcé dans `h3worker.py` (contournement d'un crash, 2026-10-26) ;
- les seuils de mémoire sont des pourcentages fixes de la RAM (`WORKER_RAM_SHARE = 0.5`, cache `RAM_PRESSURE` à 10 % de la RAM) ;
- rien ne permet de choisir un **déchargement hybride GPU/CPU** (quelles parties sur GPU, lesquelles en RAM), ni une **pause** entre générations.

Sur **8 Go / 32 Go**, les limites arrivent dans cet ordre : **le LLM ne rentre plus en VRAM** → **le UNET 21 Go est entièrement streamé** → **la RAM/commit Windows devient le goulot** (mapping safetensors 2× à la première ouverture) → **les post-traitements (ffmpeg, RTX, RIFE, checks) tournent pendant que les modèles sont encore chargés** → **les bascules de modèle coûtent 10–40 s chacune**.

Les lots **P0** (pause entre générations avec déchargement automatique), **P1** (profil mémoire 8 Go / 32 Go : `app/memory.py`, options du worker, seuils de RAM, sœur, `tools/bench_memory.py`), **P2** (encodeur texte sur CPU en `low`, libération après `encode_ahead`, garde-fou avant chargement ; écrivain LLM : contexte 8192, KV q8_0, `-fa on`, `--no-mmap`, `LLM_KEEP_ALIVE`, simultanéité contrôlée écrivain CPU ↔ modèle GPU) et **P3** (déchargement avant montage/RTX/RIFE, `STORE` conservé par `free`, arrêt du worker en 5 s, checks `lips_of` / `check_clip` / `voice.measured` en arrière-plan pendant la scène suivante, `add_silence` différé après le lancement de la scène suivante, retakes et continuations préservés) sont **implémentés et testés** dans ce dépôt (`tools/test_pipeline.py` pour P3), de même que **P4** (journal par scène avec pics VRAM/RAM, cascade OOM `free` → retry → brouillon → message clair, redémarrage proactif du worker, panneau mémoire commit/pagefile dans `/api/system` et la barre d'état ; `tools/test_p4.py`), **P5** (pause manuelle depuis la barre d'état, « Passer la pause », fenêtres horaires `PAUSE_FROM`/`PAUSE_TO`, scène en cache sans pause ni déchargement ; `tools/test_p5.py`) et la partie faisable de **P6** (assistant desktop : contrôle de la RAM et conseil pagefile/profil low ; aide intégrée et README/RU à jour ; `desktop/scripts/prepare-resources.js` embarque déjà `frontend/dist`). Restent à faire : le choix des poids quantifiés pour les petits modèles, la signature de l'installeur et la portabilité Linux/macOS, `npm run dist` testé sur Windows, et la mesure réelle sur GPU 8 Go / 32 Go avec `tools/bench_memory.py` et `data/scene_log.jsonl`.

---

## 2. Architecture actuelle (qui fait quoi)

| Couche | Fichiers clés | Rôle |
|---|---|---|
| API / file d'attente | `app/main.py`, `app/jobs.py` | Un seul job à la fois (`jobs.worker`), file `_queue`. `jobs.engine()` prépare le worker pour un modèle, arrête le LLM, libère l'ancien modèle. |
| Moteur vidéo / image | `app/engine/worker.py`, `app/engine/h3worker.py`, `app/engine/graphs.py`, `app/engine/other_graphs.py`, `app/engine/h3nodes.py` | Lance `h3worker.py` (Python du venv `engine/.venv`, cwd `engine/ComfyUI`), dialogue JSON sur stdin/stdout. `h3nodes.py` ajoute 3 nœuds maison (concat AV, cache de conditionnement `STORE`, `RemiqoraH3Cond`). |
| Graphes des modèles | `app/engine/graphs.py` (`scene`, `text_encoder`, `tail`), `other_graphs.py` (`wan`, `ltx25`, `ltx23`, `krea2`, `flux2`, `ltx_facefix`…) | Graphes au format API ComfyUI. `CLIPLoader` / `LTXAVTextEncoderLoader` sont construits avec `device: "default"` (donc GPU dès que possible). |
| Orchestration vidéo | `app/render.py` | `render.run` : boucle sur les scènes (ordre groupé par modèle via `shoot_order`), cache par clé, `shoot_scene` → `jobs.shoot`, puis checks/retakes, `facefix`, assemblage `finish()` (montage, musique, RTX/RIFE). |
| Autres générateurs | `app/picture.py` (Krea/FLUX.2), `app/facefix.py`, `app/v2v.py`, `app/beat_clip.py`, `app/autopilot.py`, `app/graph.py` | Tous finissent par appeler `COMFY.run(...)` pour exécuter un graphe sur le worker. |
| Écrivain (LLM) | `app/llm/client.py`, `app/llm/writer.py`, `app/llm/idea.py`… | `llama-server` lancé pour la durée d'un job LLM (`llm.session`) : `COMFY.free()` d'abord, puis `SERVER.start(m)`, puis `SERVER.stop()` à la fin. |
| Réglages | `app/config.py` (`.env`), `app/settings.py` (`data/settings.json`), `app/models_page.py` (page « Modèles et réglages ») | Toute clé de `settings.KEYS` est modifiable sans redémarrage et appliquée à `config` à chaud. |
| Mémoire / OS | `app/sysinfo.py`, `app/engine/winjob.py` | RAM/VRAM via `GlobalMemoryStatusEx` / `nvidia-smi` / `typeperf` ; Job Objects Windows pour tuer le worker avec l'app. **Windows uniquement.** |
| Interface | `frontend/src/lib/store.ts` (polling jobs 1 s, système 3 s), `components/StatusBar.vue`, `views/SettingsView.vue`, `components/SettingsGeneral.vue`, `views/VideoView.vue` | Bilingue RU/EN, pas de français. |
| Desktop | `desktop/` (Electron 44, `electron-builder`, `npm run dist` → `Remiqora-Video-Setup-<version>.exe`) | Installeur + fenêtre + wizard de premiers pas. |
| Moteur Python | `engine/core.txt` (commit ComfyUI épinglé `b53f77a7…`), `engine/pyproject.toml` (torch 2.12.1 cu130, `comfy-kitchen`, `comfy-aimdo`…) | Le cœur ComfyUI n'est pas dans le dépôt : il est récupéré à l'installation. |

**Taille des poids (README / `models_page.py`)** : H3 UNET 21 Go + encodeur Qwen3VL 32B 15,7 Go + VAE 5,2 + 0,6 Go + LoRA turbo 2 Go ; LTX 2.5 UNET 21,5 + Gemma 4 12B 15,4 ; LTX 2.3 checkpoint 29,1 + Gemma 3 12B 9,4 ; WAN 2.2 5B 10 + UMT5 6,7 ; Krea 2 13,5 + 5,2 ; FLUX.2 Klein 7,8 + 5,6 ; écrivain Gemma 4 E4B Q8 8,0 + mmproj 0,6.

---

## 3. Points faibles constatés (pourquoi 8 Go / 32 Go pose problème)

Légende : **Gravité** = impact sur la cible 8 Go / 32 Go (🔴 bloquant, 🟠 fort, 🟡 moyen).

| # | Point faible | Où | Gravité | Effet sur 8 Go / 32 Go |
|---|---|---|---|---|
| 1 | **LLM forcé à 100 % sur le GPU** : `-ngl 99`, modèle Q8 de 8 Go, contexte 16 384 par défaut (`LLM_CTX`). | `app/llm/client.py::LlamaServer.start` | 🔴 | Dépasse 8 Go à lui seul. Lancement OOM ou très lent (débordement en mémoire partagée). |
| 2 | **Aucun profil mémoire bas VRAM** : `COMFY_ARGS` existe (`.env`) mais aucun réglage ni passe automatique (`--lowvram`, `--reserve-vram`, cache, épinglage). `--disable-dynamic-vram` est forcé dans le worker. | `app/engine/h3worker.py`, `app/config.py` (`COMFY_ARGS`) | 🔴 | ComfyUI charge les modèles avec sa stratégie par défaut pensée pour ≥ 16 Go ; les pics LTX/H3 débordent en mémoire partagée. |
| 3 | **Pas de déchargement hybride explicite** : les encodeurs texte sont déclarés `device: "default"` (donc GPU), jamais `cpu` ; aucune politique par rôle (UNET partiel GPU, TE en RAM CPU, VAE GPU). | `app/engine/graphs.py::text_encoder`, `other_graphs.py::_ltx23_loaders` | 🔴 | Encodeur 15,7 Go (H3) ou 15,4 Go (LTX 2.5) + UNET 21 Go ne peuvent pas cohabiter sur 8 Go ; sans choix explicite, ComfyUI fait des allers-retours imprévisibles. |
| 4 | **Commit Windows / mapping safetensors** : à la première ouverture d'un `.safetensors`, le garde-fou exige `2 × taille du fichier` de commit disponible (`need = 2 * getsize`). | `app/engine/h3worker.py::_load_torch_file_guarded` | 🔴 | 21 Go × 2 = 42 Go de commit demandés pour le UNET H3 (29 Go × 2 = 58 Go pour LTX 2.3). Avec 32 Go de RAM il faut un fichier d'échange Windows dimensionné (≥ 24–32 Go) ou un chargement qui évite ce pic. |
| 5 | **Seuils mémoire calés sur 16/62 Go** : `WORKER_RAM_SHARE = 0.5` (redémarrage si > 16 Go sur 32 Go), cache `RAM_PRESSURE` = `min(10, max(2, 10 % RAM))` = 3,2 Go, réserve de commit fixe 2 Go. | `app/jobs.py::_worker_bloated`, `h3worker.py` (`EXECUTOR`) | 🟠 | Après un `free()` sur un modèle 21 Go, le processus dépasse souvent 50 % → arrêt/redémarrage complet (10–30 s) à chaque bascule ; à l'inverse le cache de sorties garde 3,2 Go de RAM inutilement. |
| 6 | **Séquentialité stricte génération → post-traitement** : `render.run` attend `lips_of`, `checks.check_clip`, `voice.measured`, `add_silence` (ffmpeg) entre chaque scène ; `finish()` lance montage/musique/RTX/RIFE **sans libérer les modèles du worker**. | `app/render.py` | ✅ corrigé (P3) | Checks et `add_silence` tournent en arrière-plan pendant la scène suivante (`render.run`, `defer_silence`) ; `finish()` décharge le worker avant le montage, la musique, RTX et RIFE. |
| 7 | **Coût des bascules de modèle** : `jobs.engine()` fait `free()` puis, si gonflé, `stop()`/`ensure()` ; `picture.ready()` duplique cette logique sans le test de RAM ; `llm.session` fait `COMFY.free()` avant chaque job LLM. | `app/jobs.py::engine`, `app/picture.py::ready`, `app/llm/client.py::session` | 🟠 | Sur 32 Go, `free()` laisse torch réserver des arènes : la RAM ne redescend pas toujours ; redémarrer le worker à chaque changement de modèle ajoute 10–40 s par bascule (Krea → FLUX.2 → H3 → LTX 2.3 → Krea dans une même vidéo). |
| 8 | **`encode_ahead` incompatible avec un déchargement** : le passage unique de l'encodeur texte stocke les conditionnements dans `h3nodes.STORE` (RAM du worker) ; `free()` vide `STORE`. | `app/jobs.py::encode_ahead`, `app/engine/h3nodes.py`, `h3worker.py` (`free`) | 🟡 | Après une pause ou un `free()`, la scène H3 suivante recharge l'encodeur 32B pour ré-encoder son prompt (perte du gain, ~13 s + pic VRAM/RAM). |
| 9 | **Écrivain non persistant et bloquant** : `llama-server` est arrêté à la fin de chaque job LLM, relancé au job suivant ; aucun réglage de couches GPU (`-ngl`), de quantification KV (`-ctk/-ctv`), de `--n-cpu-moe`, ni de contexte réduit pour petit GPU. | `app/llm/client.py` | 🟠 | Sur 8 Go le LLM doit tourner en CPU (32 Go de RAM suffisent pour Q8) ou en offload partiel ; le relancer à chaque appel coûte 5–15 s. |
| 10 | **Aucune garde VRAM/RAM proactive** : pas de vérification du budget avant `COMFY.run` ; seuls des rattrapages après coup (OOM → `free()` + retry une fois ; worker mort → restart + retry). | `app/jobs.py::shoot`, `app/engine/worker.py` | ✅ corrigé (P2/P4) | Garde-fou `_guard_load` avant chargement (P2) ; redémarrage proactif du worker (RAM/VRAM résiduelles, carte presque pleine en `low`/`cpu`) et cascade OOM `free` → retry → brouillon → message clair (P4). |
| 11 | **Estimations de durée non sensibles au mode mémoire** : `timings.py` mesure la machine mais pas le mode (VRAM partagée, lowvram) ; `cold_extra` ne distingue pas un chargement 100 % CPU. | `app/timings.py`, `app/jobs.py::cold_extra` | 🟡 | Temps restant faux en mode 8 Go. |
| 12 | **Verrouillage Windows** : Job Objects (`winjob.py`), `GlobalMemoryStatusEx`, `os.startfile`, chemins `.exe`, `LOCALAPPDATA`, `taskkill` implicite. `sysinfo.ram()` renvoie `None` hors Windows → `_worker_bloated()` renvoie `False`. | `app/engine/winjob.py`, `app/sysinfo.py`, `app/main.py` | 🟡 | Pour l'application desktop compilée, Linux/macOS nécessiteraient `psutil` (déjà dans le venv moteur) et un équivalent de Job Object ; aujourd'hui seule Windows est supportée. |
| 13 | **Pas de réglage de pause / repos entre générations** : aucun mécanisme de pause, aucun déchargement planifié. | `app/jobs.py`, `app/render.py`, `app/graph.py` | ✅ corrigé (P0) | Voir §5 : `app/pauses.py`, `GEN_PAUSE`, UI Réglages + barre d'état. |

---

## 4. Plan d'optimisation par phases

### P0 — Pause entre générations avec déchargement automatique ✅ (fait dans ce lot)

Voir §5 pour le détail. Résultat : `GEN_PAUSE` (0 ou 30 s … 20 min), porte unique dans `Engine.run`, déchargement `COMFY.free()` + arrêt du processus worker s'il garde > 35 % de la RAM, compte à rebours visible dans la barre d'état et l'écran Vidéo, annulation propre.

### P1 — Profil mémoire « 8 Go / 32 Go » ✅ (fait dans ce lot)

**But** : que le worker et le LLM respectent un budget mémoire explicite au lieu de seuils codés en dur.

1. **Nouvelles clés de config / réglages** (dans `settings.py`, `config.py`, page « Réglages → Général ») :
   - `VRAM_BUDGET_GB` (auto-détecté via `sysinfo.vram()`, 0 = auto, surchargeable) ;
   - `OFFLOAD_MODE` : `auto` (déduit de la VRAM : `< 6 Go → cpu`, `6 à < 12 Go → low`, `≥ 12 Go → high`, pas de carte vue → `high`), `high` (comportement actuel), `low` (8 Go), `cpu` (tout en RAM) ;
   - `WRITER_DEVICE` : `auto` (GPU en `high`, CPU en `low`/`cpu`) | `gpu` (-ngl 99) | `cpu` (-ngl 0) | `split:N` (-ngl N).
2. **Paramètres du worker selon le mode** (`app/memory.py`, `app/engine/worker.py::ensure`, `h3worker.py`) :
   - `--disable-dynamic-vram` **reste dans tous les profils** : le commentaire du dépôt dit que le dynamic VRAM du cœur (23.10) a planté sur l'encodeur texte H3 en chargement partiel (2026-10-26) ; c'est justement le mode `low` qui charge par morceaux. En `low`, `--lowvram` (sans dynamic VRAM : encodeurs texte sur CPU, UNET chargé par morceaux via la VRAM, d'après `comfy/cli_args.py` en amont) ; en `cpu`, `--novram` (ou `--cpu` si le cœur ne connaît pas `--novram`) ; `high` : rien de plus qu'avant. Décision : diverge du texte initial de ce plan (« ne plus forcer `--disable-dynamic-vram` ») pour ne pas réintroduire le crash connu.
   - `--reserve-vram` = **marge réservée pour l'OS et l'affichage** (sémantique ComfyUI : ce n'est pas budget − marge) : 1 Go si le budget ≤ 12 Go, 1,5 Go au-delà, en `low` et `cpu` seulement ; 0 en `high`.
   - Les flags ne sont passés que s'ils existent dans le `comfy/cli_args.py` du cœur installé (lu une fois, cache par mtime ; fichier absent → aucun flag du profil) ; jamais de doublon ; jamais deux flags du groupe exclusif `--lowvram/--novram/--cpu/--highvram/--gpu-only` ; `COMFY_ARGS` (`.env`) gagne toujours (un flag du groupe donné par l'utilisateur retire celui du profil ; un flag du profil déjà donné n'est pas répété).
   - `--disable-pinned-memory` : **pas activé par défaut** (gain incertain, risque de perf) ; à tester via `COMFY_ARGS` — reste en P2.
   - `EXECUTOR` (`RAM_PRESSURE`) : en `low`/`cpu`, `max(1 Go, 5 % RAM)` plafonné à 4 Go et 50 % d'inactif ; en `high`, comme avant (`min(10, max(2, 10 % RAM))`, inactif = RAM) ; réserve de commit `max(2 Go, 8 % RAM)` (2,56 Go sur 32 Go).
3. **Seuils adaptatifs** : `memory.worker_ram_share(ram)` = 0,35 jusqu'à 36 Go, 0,5 au milieu (cible 16/62), 0,55 à partir de 48 Go, 0,5 si inconnu — utilisé par `jobs._worker_bloated()` et `pauses._unload()`. Doublon supprimé : `jobs.worker_for(job, model)` porte les règles du worker (arrêt du LLM, dossiers, attention, signature du profil mémoire, `free()`, test de gonflement, `stop()`/`ensure()`) et `jobs.engine()`, `picture.ready()` et `picture.edit()` passent par lui.
4. **Fichier d'échange** : documenté dans `.env.example` et les Réglages (alerte si le commit Windows a moins de 24 Go de pagefile en `low`/`cpu`) ; sinon le garde-fou `2 × taille` de `h3worker.py` refusera d'ouvrir le UNET 21 Go. Le wizard `desktop/` reste en P6.
5. **Mesure** : `tools/bench_memory.py` lance une génération par modèle (`--model`, `--all`) sur le chemin réel (`jobs.shoot`, `picture.generate`), échantillonne chaque seconde VRAM (nvidia-smi), RAM du worker, RAM système et commit, et rend un verdict : pic VRAM ≤ budget − réserve + 0,5 Go (7,5 Go sur une carte 8 Go en `low`), RAM worker vs part de redémarrage, commit restant ≥ 2 Go ; écrit `data/bench_memory.json`.

**Résultat attendu** : H3 et LTX 2.5 démarrent sur 8 Go sans OOM, avec une vitesse réduite (streaming des poids) mais stable. **État** : code et tests unitaires faits (`tools/test_memory.py`, 61 vérifications ; non-régression P0 OK ; build frontend OK) ; la mesure réelle sur une carte 8 Go / 32 Go et le contrôle visuel de la carte Réglages restent à faire sur la machine cible.

### P2 — Déchargement hybride GPU / CPU explicite (code fait ; mesure réelle à faire)

**But** : mettre sur le GPU seulement ce qui y gagne, le reste en RAM (32 Go).

**État** : points 1, 2, 3, 4 et 5 faits et testés (`tools/test_hybrid.py`, `tools/test_p2llm.py` ; non-régression P1/P0 OK ; build frontend OK). Seule la quantification des petits modèles (choix de fichiers de poids, point 2) demande une mesure sur la vraie carte 8 Go.

1. **Encodeurs texte sur CPU** ✅ : `TEXT_ENCODER_DEVICE` (`auto` | `gpu` | `cpu`, dans `config.py`, `settings.py` — groupe `PROFILE` — et la carte « Profil mémoire » des Réglages ; `.env.example`) ; `memory.resolve()` rend `text_encoder_device` : `cpu` en `low`/`cpu`, `"default"` (GPU) en `high` ; `graphs.text_encoder()` (H3, LTX 2.5, WAN, Krea 2, FLUX.2) et `other_graphs._ltx23_loaders()` (LTX 2.3) prennent ce `device`. Valeurs vérifiées dans le cœur épinglé (`CLIPLoader` et `LTXAVTextEncoderLoader` : `["default", "cpu"]`). Le TE (15,7 Go H3, 15,4 Go LTX 2.5, 9,4 Go LTX 2.3) sort de la VRAM.
2. **Politique de libération par rôle** :
   - après `encode_ahead` ✅ : le graphe du passage porte un nœud maison `RemiqoraUnload` (`h3nodes.py`, lié après le dernier `RemiqoraKeep`) qui fait `mm.unload_all_models()` + `soft_empty_cache()` **sans vider `STORE`** (le `free` du worker, lui, vide `STORE`) ; `RemiqoraKeep` rend maintenant son conditioning pour porter le lien ; `jobs.ahead_graph()` construit ce graphe et `jobs.encode_ahead()` met `COMFY.warm = False` après succès (plus aucun modèle dans le worker, le UNET de la scène se charge sur une carte libre) ;
   - garder VAE/Audio VAE sur GPU (petits : 0,3–5,2 Go) — ✅ déjà le cas, aucun `device` forcé sur leurs nœuds ;
   - UNET en streaming lowvram (P1) ou, pour les modèles ≤ 8 Go (FLUX.2 Klein 7,8, WAN 5B 10 en Q8/Q4, Krea 2 13,5 en Q4), quantifier davantage pour un chargement complet en VRAM — reste à choisir les fichiers de poids sur la vraie carte ;
3. **Écrivain sur CPU** ✅ : `app/llm/client.py::LlamaServer.start` :
   - `WRITER_DEVICE=cpu` → `-ngl 0`, `-c 8192` (`memory.writer_ctx()` plafonne `LLM_CTX` à 8192 pour `-ngl 0`), `-ctk q8_0 -ctv q8_0`, `-fa on`, `--no-mmap` si la RAM connue fait ≥ 24 Go ou est inconnue (`memory.writer_args()`) ;
   - `WRITER_DEVICE=split:N` → `-ngl N` (commande GPU inchangée ; `--n-cpu-moe` non ajouté) ;
   - `WRITER_DEVICE=gpu` → `-ngl 99` (comportement actuel, commande inchangée) ;
   - `LLM_KEEP_ALIVE` (0–3600 s, défaut 0 ; Réglages → Сценарист, `.env`) : `Writer.hold()` garde `llama-server` vivant après le job ; `Writer.stop()` (donc `jobs.worker_for`, un changement de modèle, les réglages, la fermeture) annule le minuteur ; une session du même modèle réutilise le serveur lancé.
4. **Simultanéité contrôlée** ✅ : `memory.writer_parallel(prof, ram, unet_gb, encode)` n'est vrai que si `writer_ngl == 0`, aucun `encode_ahead` en cours (`jobs.encoding_ahead()`) et RAM libre > plus gros fichier de poids + 6 Go (`PARALLEL_HEADROOM_GB`) ; `llm.session` saute alors `COMFY.free()` et `jobs.worker_for` saute `llm.SERVER.stop()`, sinon l'exclusion actuelle reste.
5. **Garde-fou** ✅ : `memory.load_check(need_gb, profil, vram, commit)` (fonction pure, testée) — commit Windows : `2 × plus gros fichier de poids + max(2 Go, 8 % RAM)` (44,6 Go pour H3 21 Go sur 32 Go) ; VRAM libre : `high` → `min(need, moitié du budget) + réserve` (8 Go sur une carte 16 Go pour H3, qui streame le reste), `low` → `réserve + 0,5 Go`, `cpu` → `réserve`. `jobs._guard_load(job, model)` tourne dans `jobs.worker_for()` quand le worker n'est pas chaud pour ce modèle (processus neuf, bascule de modèle, passage TE) : `free()` d'abord si le worker tenait encore quelque chose, puis refus avec message clair (RU/EN) disant combien de Go il faut, combien sont libres et quoi faire (fermer des programmes, agrandir le fichier d'échange) + rappel `low_ram()` le cas échéant. Le garde-fou par fichier du worker (`_load_torch_file_guarded`, `_make_room`) reste en seconde ligne. Non vérifié sur Windows réel (sysinfo renvoie None ici : le contrôle est sauté).

### P3 — Pipeline et recouvrement (code fait ; mesure réelle à faire)

**But** : ne plus bloquer le GPU entre deux scènes.

**État** : tous les points sont faits et testés sans GPU (`tools/test_pipeline.py` ; non-régression P0–P2 OK ; build frontend OK) ; le gain réel reste à mesurer sur la machine 8 Go / 32 Go.

1. **Checks en arrière-plan** ✅ : dans `app/render.py::run`, la scène qui vient d'être tournée reste « pending » ; juste après le lancement de la génération suivante, `begin()` démarre dans des fils `lips_of` (chant), `check_clip` + `calm` et `voice.measured` ; `settle()` applique ensuite les retakes demandés (même worker, après le tour suivant ; un retake relance aussi ses checks) puis enregistre la prise dans `shots`, `pngs`, la progression et le storyboard. Une continuation dont la source est la scène pending la résout avant de calculer son cadre de départ (elle part du dernier cadre de la prise retenue) ; `stop_after` résout la scène pending puis marque le reste « skipped » ; `encode_ahead` (première scène H3) résout aussi la scène pending avant son passage. `add_silence` (modèles sans son, WAN) est sorti de `shoot_scene` (`defer_silence=True`) et démarre dans `emit_silence()` après le lancement de la génération suivante ; les checks d'une scène attendent la fin de sa piste muette (`after`), et chaque retake d'un modèle sans son reçoit sa propre piste. Les tâches restantes sont annulées dans le `finally` de `run`.
2. **Libérer avant `finish()`** ✅ : `render.finish` appelle `pauses._unload()` (`COMFY.free()` + arrêt du worker s'il garde la RAM) avant `edit.render`, la musique et `post.finish` (RTX Video, RIFE).
3. **Préserver conditionnements pendant la pause** ✅ : le `free` de `h3worker.py` ne vide plus `STORE` (les conditionnements sont petits : 0,4–20 Mo) ; `RemiqoraH3Cond` ré-encode si le worker a redémarré (STORE perdu).
4. **Regrouper par modèle** ✅ (vérifié, rien à changer) : `shoot_order()` (storyboard) et `_pick()` (graphe) groupaient déjà ; `facefix.make_many` fait tous les ancres Krea puis tous les morceaux LTX ; `beat_clip` ne dessine que des images Krea puis des scènes du même modèle vidéo ; `actors` n'appelle que Krea.
5. **Générer en parallèle quand c'est possible** ✅ (même chantier que le point 1 pour les checks et `add_silence`) : les étapes purement CPU tournent avec le GPU ; les générations GPU restent sérialisées (un seul worker).
6. **Démarrage worker** ✅ : le worker reste chaud après un job en local (rien ne l'arrête entre deux jobs en file : seuls `GEN_PAUSE`, une bascule/gonflement dans `worker_for`, les réglages et la fermeture l'arrêtent) ; `Worker.stop()` attend 5 s au lieu de 10 s.

### P4 — Robustesse mémoire et mesures (code fait ; mesure réelle à faire)

**État** : points 1, 2, 3 et 4 (panneau mémoire commit/pagefile dans `/api/system`, `StatusBar.vue`, Réglages) faits et testés sans GPU (`tools/test_p4.py` ; non-régression P0–P3 OK) ; la mesure réelle sur 8 Go / 32 Go reste à faire.

1. **Journal par scène** ✅ : `timings.watch_peaks` échantillonne toutes les secondes (nvidia-smi et RAM du worker) pendant que le graphe tourne ; `timings.record` ajoute à `data/scene_log.jsonl` (500 dernières lignes) une ligne par scène : heure, job, modèle, qualité, taille, frames, durée, pics VRAM / RAM worker, profil mémoire (`mode`), froid/chaud, retries, `ok` (et `error` pour un échec). `timings.scenes()` relit le journal ; `timings.json` pour les estimations ne change pas.
2. **Cascade OOM** ✅ : `jobs.shoot` reconnaît les messages d'OOM (CUDA, torch, allocation, fichier d'échange trop petit) → `COMFY.free()`, redémarrage du worker s'il tient encore RAM/VRAM (`_stale_reason`), même scène une fois de plus → `OutOfMemory` (sous-classe d'`EngineError`). `render.shoot_scene` refait alors une scène `final` au format brouillon (nouvelle clé de cache, `draft: true`) ; `jobs._run_scene` (Labo) fait de même et met à jour les paramètres/métadonnées. Si le brouillon ne tient pas non plus : message clair RU/EN (mémoire vidéo insuffisante, quoi fermer ou changer, rappel pagefile / RAM basse).
3. **Redémarrage proactif** ✅ : `memory.vram_low` (moins de 5 % de la carte libre) et `memory.worker_stale` (worker froid tenant plus que sa part de RAM ou > 0,5 Go de VRAM après déchargement, ou carte presque pleine) ; `jobs.worker_for` (avant chaque scène) redémarre un worker froid encombré, et en profil `low`/`cpu` libère + redémarre une fois par processus (`Worker.reclaimed`) un worker chaud dont la carte est presque pleine ; `pauses._unload` et la bascule de modèle utilisent le même test. Profil `high` inchangé (mêmes règles qu'avant).
4. Panneau « Diagnostic mémoire » (barre d'état : RAM, VRAM, détenteurs, commit Windows / fichier d'échange) — **fait** (`/api/system` → `commit`, ligne « Память с подкачкой » dans le panneau).

### P5 — Scheduler de pauses avancé (extension de P0) — code fait

**État** : fait et testé sans GPU (`tools/test_p5.py`).

- **Fait** — Pause uniquement entre scènes **réellement générées** : `render.shoot_scene` rend une scène en cache avant `on_start` et `jobs.shoot` (ni pause ni déchargement ; testé avec `GEN_PAUSE` actif) ; le temps passé sur du cache écoulé réduit la pause restante.
- **Fait** — Option « ne pas décharger si la scène suivante est déjà en cache » : c'est le même chemin (retour `cached: True` avant le moteur).
- **Fait** — Fenêtres horaires `PAUSE_FROM` / `PAUSE_TO` (HH:MM local, vide = off, traverse minuit ; `pauses.night_remaining()`, `settings.QUIET`, carte Pause des Réglages, `.env.example`) ; pause manuelle depuis la barre d'état (`POST /api/pause {seconds}` : 900/1800/3600 s, 0 annule ; `POST /api/pause/skip`).
- **Fait** — Bouton « Пропустить паузу » (`POST /api/jobs/{id}/skip-pause`, `pauses.skip`) dans la pastille quand la tâche attend (pause manuelle, repos `GEN_PAUSE` ou heures calmes) ; `/api/system` expose `pause`, la barre d'état l'affiche et propose les boutons 15/30/60 min.

### P6 — Application desktop compilée (partie faisable faite)

Le dépôt contient déjà `desktop/` (Electron + `electron-builder`, `npm run dist` → `Remiqora-Video-Setup-<version>.exe`, wizard de premiers pas, `desktop/src/server.js` lance l'API sur 127.0.0.1:8810).

1. **Fait** — `frontend/dist` (carte Pause, barre d'état) est dans `KEEP` de `desktop/scripts/prepare-resources.js` et part dans l'installeur.
2. **Fait (partie faisable)** — `desktop/src/bootstrap/checks.js` lit `os.totalmem()` et ajoute une ligne RAM (avertissement sous 32 Go) ; `desktop/renderer/app.js` (`checkRow`) et `i18n.js` (RU/EN) conseillent le profil `low` et un pagefile de 24–32 Go. La proposition automatique `low`/`high` est déjà faite par `app/memory.py` (`auto`) côté serveur.
3. **À faire** — Portabilité Linux/macOS : remplacer `winjob.py` (Job Objects) par `psutil` / groupes de processus, `sysinfo.ram()` par `psutil.virtual_memory()`, `os.startfile` par `xdg-open`/`open`, chemins `.exe` → `/` ; `winjob.kill_with_us` a déjà un retour `None` hors Windows.
4. **Fait pour la doc, reste à faire** — `GEN_PAUSE`, `PAUSE_FROM`/`PAUSE_TO`, le profil mémoire et la pause sont documentés dans l'aide intégrée (`help.ts`, `help.en.b.ts`), `.env.example`, `README.md`, `README.ru.md` ; signature de l'installeur (SmartScreen) et mises à jour automatiques : non faisables ici. Critère `npm run dist` testé sur Windows 8 Go / 32 Go : non fait ici (pas de Windows ni de GPU).

---

## 5. Lot P0 livré : la pause entre générations

### 5.1 Comportement

- Réglage **`GEN_PAUSE`** (secondes) dans « Réglages → Général » (carte « Pause entre générations ») et dans `.env` :
  - `0` = aucune pause (valeur par défaut, comportement d'origine inchangé) ;
  - `30 s` à `5 min` par pas de **30 s** : 30, 60, 90, 120, 150, 180, 210, 240, 270, 300 ;
  - `5 min` à `10 min` par pas de **1 min** : 360, 420, 480, 540, 600 ;
  - `10 min` à `20 min` par pas de **2 min** : 720, 840, 960, 1080, 1200.
- La pause s'applique **entre deux générations** : scènes d'un storyboard, nœuds d'un graphe, scènes en file dans le Labo, prises d'un beat-clip, images Krea/FLUX.2, morceaux de `facefix`, `v2v`. Le passage d'encodage texte en avance (`jobs.encode_ahead`) n'est pas une génération : il ne déclenche ni n'arme de pause.
- La minuterie part de **la fin de la génération précédente** : le temps déjà passé en post-traitement (checks, voix, assemblage) est déduit ; il reste à attendre le complément.
- Pendant la pause : `COMFY.free()` décharge les modèles (VRAM + RAM) ; si le processus worker garde encore plus de **35 % de la RAM totale** après `free()`, il est arrêté (`COMFY.stop()`) puis relancé automatiquement à la génération suivante. En mode cloud, `free` est envoyé au worker distant.
- La génération suivante recharge le modèle nécessaire (le temps de chargement à froid est déjà compté dans les estimations).
- Annulation : « Arrêter » pendant la pause l'interrompt proprement (état `pause` retiré). « Arrêter après la scène en cours » supprime la pause.
- Visibilité : la barre d'état affiche « **pause N s · modèles déchargés** » et le compte à rebours ; l'écran Vidéo affiche la même information dans l'étape « Modèle et encodeur » et sous la barre de progression.

### 5.2 Implémentation

| Fichier | Changement |
|---|---|
| `app/pauses.py` (nouveau) | `choices()`, `ended()`, `reset()`, `remaining()`, `before_generation(job)`, `_unload()`, `_wait()`. Constantes `MIN_REST = 0.5 s`, `RAM_KEEP_SHARE = 0.35`. |
| `app/config.py` | `GEN_PAUSE_CHOICES`, `GEN_PAUSE` (env `GEN_PAUSE`, défaut 0, valeur hors liste → 0). |
| `app/engine/comfy.py` | `Engine.run(graph, on_node, on_progress, generation=True)` : porte d'entrée unique pour toutes les générations (locales et distantes) — attend la pause avant, arme la minuterie après. Tous les appelants existants (`render.shoot_scene`, `picture.generate/edit`, `facefix`, `v2v`, graphe, beat-clip) sont couverts sans modification. |
| `app/jobs.py` | `current()` (job en cours) ; `encode_ahead` appelle `COMFY.run(..., generation=False)`. |
| `app/settings.py` | Clé `GEN_PAUSE` validée contre `config.GEN_PAUSE_CHOICES`, sauvegardée dans `data/settings.json`. |
| `app/models_page.py` | `app_settings()` expose `pause: {value, choices, default, own}`. |
| `frontend/src/components/SettingsGeneral.vue` + `locales/settings.ts` | Carte « Pause entre générations » avec liste déroulante formatée (« sans pause », « 30 s », « 1 min 30 s », « 20 min »). |
| `frontend/src/components/StatusBar.vue` + `locales/status.ts` | Texte « pause N s · modèles déchargés » dans la pastille et le panneau. |
| `frontend/src/views/VideoView.vue` + `locales/video.ts` | Compte à rebours dans l'étape « Modèle et encodeur » et sous la progression. |
| `.env.example` | Documentation de `GEN_PAUSE`. |
| `tools/test_pauses.py` (nouveau) | Test sans GPU : choix, validation/sauvegarde, porte `Engine.run`, déchargement, annulation. |

### 5.3 Vérifications faites

- `.venv/bin/python tools/test_pauses.py` → **all ok** (23 vérifications).
- `.venv/bin/python tools/test_app_settings.py` → **all ok** (non-régression de la page Réglages).
- `cd frontend && npm run build` (vue-tsc + vite) → **OK**.
- Non vérifié ici : le comportement réel du worker ComfyUI/GPU (pas de GPU ni de poids dans cet environnement) et le rendu visuel des écrans (à contrôler dans l'application).

### 5.4 Limites connues de P0

- ~~Après une pause, `COMFY.free()` vide `STORE`~~ — corrigé en P3 : le `free` du worker conserve `STORE` (seul un redémarrage du worker le perd, et `RemiqoraH3Cond` ré-encode alors tout seul).
- `timings.py` peut compter une scène comme « chaude » alors que la pause a arrêté le worker (écart d'estimation, sans conséquence fonctionnelle).
- La pause est en mémoire du serveur : un redémarrage du studio la remet à zéro.
- En mode cloud, le déchargement libère la VRAM du serveur loué mais la facturation horaire continue pendant la pause.

---

## 6. Budget mémoire cible (8 Go VRAM / 32 Go RAM)

| Ressource | Usage | Budget |
|---|---|---|
| VRAM | UNET en streaming lowvram (H3 / LTX) | ~5–6,5 Go |
| VRAM | VAE + Audio VAE | 0,3–1,5 Go |
| VRAM | Marge système / affichage | ≥ 1 Go |
| VRAM | Écrivain (LLM) | 0 Go par défaut (CPU) ; jusqu'à ~4 Go si GGUF Q4 et `-ngl` partiel |
| VRAM | RTX Video / RIFE (après libération des modèles) | 1–3 Go |
| RAM | UNET streamé (H3 21 Go / LTX 2.5 21,5 Go) | ~21–22 Go |
| RAM | Encodeur texte (un seul à la fois) | 9–16 Go **non simultanés** avec le UNET |
| RAM | Écrivain CPU (Q8 8 Go + KV) | ~9–10 Go, **non simultané** avec le UNET sauf RAM libre > 16 Go |
| RAM | OS + studio + ffmpeg | ~5–7 Go |
| Commit | Pagefile Windows | ≥ 32 Go recommandé (pic 2× à la première ouverture d'un safetensors) |

Règle d'or sur 32 Go : **ne jamais avoir UNET + encodeur texte + écrivain chargés en même temps** ; l'ordre doit être : encodeur (encodage) → libération → UNET (échantillonnage) → libération → VAE/décodage → post-traitement sans modèles.

---

## 7. Ordre conseillé et critères d'acceptation

1. **P1** (profil mémoire + args worker) — critère : une scène H3 brouillon 5 s 960×544 se termine sur 8 Go / 32 Go sans OOM ; pic VRAM ≤ 7,5 Go ; pic RAM worker ≤ 28 Go ; pagefile documenté.
2. **P2** (TE sur CPU + écrivain CPU/partiel) — critère : rédaction d'un storyboard + scène H3 sans dépasser 8 Go ; mesure du temps par scène avant/après.
3. **P3** (pipeline) — critère : checks et `add_silence` ne bloquent plus la scène suivante ; RTX/RIFE ne tournent plus avec les modèles chargés.
4. **P4** (robustesse/mesures) — critère : journal par scène avec pics mémoire ; OOM résolu par cascade ou message clair.
5. **P5** (scheduler avancé) — code fait et testé (`tools/test_p5.py`) : pause manuelle, « Passer la pause », fenêtres horaires, scène en cache sans pause.
6. **P6** (desktop) — partie faisable faite (ligne RAM dans l'assistant, aide, README) ; critère restant : `npm run dist` produit un installeur incluant les nouveaux réglages, testé sur une machine 8 Go / 32 Go.

Chaque phase se valide par : `tools/test_pauses.py`, `tools/test_app_settings.py`, `tools/test_worker_crash.py`, `tools/test_p4.py`, `tools/test_p5.py`, `npm run build` (frontend), puis un essai réel sur GPU (non réalisable dans cet environnement).

---

## 8. Fichiers touchés par ce lot

- Ajoutés : `app/pauses.py`, `tools/test_pauses.py`, `PLAN.md`, `CHECKLIST.md`.
- Modifiés : `app/config.py`, `app/engine/comfy.py`, `app/jobs.py`, `app/settings.py`, `app/models_page.py`, `.env.example`, `frontend/src/components/SettingsGeneral.vue`, `frontend/src/components/StatusBar.vue`, `frontend/src/views/VideoView.vue`, `frontend/src/locales/settings.ts`, `frontend/src/locales/status.ts`, `frontend/src/locales/video.ts`.

---

## 9. Lot P7 — usure du SSD : supprimer les écritures du page file

Objectif : pendant une génération, le worker ne doit plus écrire dans le page file Windows. Ce qui a été fait, par
étapes et sans changer le profil `high` :

- **Mesure (`app/diskio.py`)** : une ligne par seconde dans `data\io\YYYYMMDD.csv` — octets écrits par le worker
  (et ses enfants quand psutil est là), page file utilisé, RAM libre, pic RAM, VRAM utilisée, température GPU,
  étape et steps/s. Résumé ajouté au journal des scènes (`written_mb`, `pagefile_peak_gb`, `pagefile_growth_gb`
  dans `data\scene_log.jsonl`) ; `tools/bench_memory.py` écrit `data\bench_memory.csv`, contrôle les cibles
  (écrit ≤ vidéo + 128 Mo, page file +0,5 Go max, température) et sert au tableau avant/après.
- **A — poids en lecture seule (`app/engine/h3mmap.py`, `h3worker.py`)** : en `low` et `cpu` (`WEIGHTS_MMAP=auto`),
  les `.safetensors` sont mappés avec `mmap.ACCESS_READ` (pages propres, sans copie, un mapping par fichier partagé
  entre les tenseurs) et le modèle de diffusion reçoit `assign=True` : les paramètres **sont** les tenseurs mappés
  (les couches quantifiées int8 convrot / fp8 gardent aussi le tenseur mappé). L'encodeur texte (`CLIP.load_sd`,
  `can_assign_sd`) et le VAE (`VAE.__init__`, `load_state_dict` forcé `assign=True`) reçoivent aussi les tenseurs mappés. Plus de commit 2×, plus de copie
  anonyme. Tout fichier inhabituel (en-tête, dtype) retombe sur le chargeur du cœur. `WEIGHTS_MMAP=off` = ancien
  chargeur. La garde de chargement (`memory.load_check`) demande désormais 1× la taille + réserve (23,6 Go pour H3
  sur 32 Go) en `ro_mmap`, 2× (47 Go) en `high`.
- **B — un seul modèle à la fois (`jobs.shoot`, `_encode_scene_ahead`)** : une scène H3 seule, un retake ou une scène
  non couverte par `encode_ahead` fait d'abord sa passe encodeur (graphe `text_part` + `RemiqoraUnload`), puis la
  scène reprend le conditionnement gardé (`RemiqoraH3Cond`). L'encodeur (15,7 Go) et le UNET (21 Go) ne partagent
  plus les 32 Go de RAM. Repli automatique sur le nœud H3 d'origine si la passe échoue. `KEPT` est oublié dès que
  le worker s'arrête (pause, changement de profil, crash).
- **C — moins d'épinglage** : `--disable-pinned-memory` est passé en `low` et `cpu` (le cœur épinglait sinon jusqu'à
  40 % de la RAM via `cudaHostRegister`) ; l'écrivain CPU n'a plus `--no-mmap` (le GGUF de 8 Go reste mappé en
  lecture seule au lieu d'être copié en RAM).
- **D — garde-fou page file** : en `low` et `cpu`, si le page file augmente de plus de `PAGEFILE_GUARD_GB` (1 Go par
  défaut) pendant 3 secondes de suite, la scène est interrompue (`COMFY.interrupt`) avec un message clair RU/EN
  (pas de relance OOM). `0` désactive le garde-fou.
- **E — décodage par morceaux** : en `low` et `cpu`, H3 et WAN décodent avec `VAEDecodeTiled` (comme LTX le faisait
  déjà) ; `TILED_DECODE=off` revient au `VAEDecode` simple. `SaveVideo`/`CreateVideo` du cœur encodent déjà en
  une passe via PyAV ; les PNG ne sont écrits que pour RIFE, après déchargement des modèles.
- **F — hors ligne** : pas de nouvelle quantification dans ce lot (les poids int8 convrot actuels se chargent déjà
  en lecture seule) ; les journaux restent bornés (500 lignes de scène, 120 lignes de timings, un JSON par réponse
  LLM en cache).
- **G — déchargement réel de l'encodeur et mémoire rendue au système (mesure réelle du 2026-12-20)** : en `low`,
  `unload_all_models()` du cœur ne parcourt que les GPU (`get_all_torch_devices`) : l'encodeur texte sur CPU restait
  chargé (14,6 Go mappés résidents) pendant le chargement et tout l'échantillonnage de l'UNET (21 Go) → pression RAM,
  pages privées sales écrites dans le page file (+1,1 Go au premier pas). `RemiqoraUnload` libère aussi le CPU
  (`mm.free_memory(1e30, torch.device("cpu"))`) et le worker remet le cache de l'exécuteur à zéro après une passe
  encodeur (l'objet CLIP en cache gardait le modèle vivant) ; `app/engine/worker.py` lance le worker avec
  `MIMALLOC_PURGE_DELAY=0` et `MIMALLOC_PURGE_DECOMMITS=1` (la mémoire CPU libérée par torch revient tout de suite au
  système au lieu de rester dans mimalloc) ; `sysinfo.process_ram` lit la mémoire privée seule (plus le working set,
  qui comptait les pages mappées propres).

Critères d'acceptation (à vérifier sur le PC Windows 8 Go / 32 Go, voir AGENTS.md étape 3 point 11) : octets écrits
≈ taille de la vidéo + journaux ; page file quasi plat pendant la scène ; image identique ; pas de baisse de vitesse
non signalée. `high` (16 Go / 62 Go) reste sur l'ancien chargeur, le `VAEDecode` simple et sans passe encodeur par
scène.

Mesures réelles (2026-12-20, PC de l'utilisateur : RTX 3070 Laptop 8 Go / 32 Go, `low`, H3 brouillon 5 s, installation
réelle `H:` liée au worktree, `tools/bench_memory.py` ; `data/bench_memory_run1_noguard.csv` et `data/bench_memory.csv`) :

| | avant (ancien code, garde-fou coupé) | après (garde-fou 1 Go actif) |
| --- | ---: | ---: |
| durée | 745,7 s | 857,3 s (~63–65 s/it) |
| pic VRAM | 6,9 Go | 6,8 Go |
| octets écrits par le worker | 5,0 Mo | 4,8 Mo (vidéo 2,2 Mo) |
| page file : pic / croissance | 6,61 Go / **+2,06 Go** (2 paliers pendant l'échantillonnage) | 5,37 Go / **+0,49 Go** (une fois, au décodage VAE) |
| page file pendant les 8 étapes | +1,06 Go au pas 1→2 | **plat à 4,84–4,86 Go** |
| pic commit | 63,8 Go | 50,2 Go / 70,4 Go |
| mémoire privée du worker (échantillonnage) | 9,4 Go (pic 16,6 Go) | 7,0–7,1 Go (dont ~4 Go de VRAM comptée dans le commit par WDDM) |

Le garde-fou ne s'est pas déclenché. La VRAM et la construction du VAE (tenseurs vides fp32 avant `assign=True`, ~10 Go
de commit transitoire, jamais écrits) comptent dans `PrivateUsage` sous Windows : c'est le pic « worker RAM » du banc.

Fichiers : ajoutés `app/diskio.py`, `app/engine/h3mmap.py`, `tools/test_diskio.py` ; modifiés `app/config.py`,
`app/memory.py`, `app/jobs.py`, `app/timings.py`, `app/pauses.py`, `app/sysinfo.py`, `app/engine/h3worker.py`,
`app/engine/h3nodes.py`, `app/engine/worker.py`, `app/engine/graphs.py`, `app/engine/other_graphs.py`, `tools/bench_memory.py`, tests (`test_memory.py`,
`test_p2llm.py`, `test_hybrid.py`, `test_p4.py`), `.env.example`, `AGENTS.md`, `README*.md`, `CHECKLIST.md`, aide et
réglages de l'interface (`help*.ts`, `settings.ts`, `SettingsGeneral.vue`).
