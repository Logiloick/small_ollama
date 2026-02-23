# Phase 6 — Rapport comparatif : Multi-GPU avec OLLAMA_SCHED_SPREAD=true

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b MoE hybride Mamba-2)
**Serveur** : 8× NVIDIA L40S (45 Go VRAM chacune, PCIe Gen4 x16, interconnexion PHB — pas de NVLink)
**Ollama** : v0.16.3 avec OLLAMA_SCHED_SPREAD=true
**Protocole** : 3 runs par point, médiane reportée. Résultats individuels par session.

---

## 1. Distribution VRAM — Vérification du spread

Le spread est **confirmé fonctionnel** : le modèle est réellement distribué sur les GPU visibles, au lieu d'être concentré sur GPU 0.

| Config | GPU 0 | GPU 1 | GPU 2 | GPU 3 | Total | Attendu (~20 Go / N GPU) |
|---|---|---|---|---|---|---|
| 1 GPU (ref) | 20 155 | — | — | — | 20 155 | 20 Go |
| 2 GPU sans spread | 20 158 | 0 | — | — | 20 158 | modèle sur GPU 0 |
| **2 GPU spread** | **10 527** | **13 925** | — | — | **24 452** | ~10 Go/GPU |
| 4 GPU sans spread | 20 164 | 0 | 0 | 0 | 20 164 | modèle sur GPU 0 |
| **4 GPU spread** | **5 857** | **8 769** | **9 147** | **8 877** | **32 650** | ~5 Go/GPU |

**Observation** : La VRAM totale utilisée augmente avec le nombre de GPU (overhead du contexte CUDA + structures de gestion par GPU). Le modèle est bien splitté mais avec un surcoût mémoire non négligeable.

---

## 2. Mono-session — Prefill en fonction de la taille du prompt d'entrée

Sortie fixée à 50 tokens, prompt d'entrée croissant de 100 à 16 000 tokens.

### Tableau brut (t/s)

| Input tokens | 1 GPU (ref) | 2 GPU spread | 4 GPU spread |
|---|---|---|---|
| 100 | 1 591 | 1 401 | 1 138 |
| 500 | 2 952 | 2 431 | 1 750 |
| 1 000 | 2 934 | 2 990 | 1 890 |
| 2 000 | 3 108 | 3 240 | 1 965 |
| 4 000 | 3 098 | 3 479 | 2 001 |
| 8 000 | 3 137 | 3 498 | 1 997 |
| 16 000 | 3 120 | 3 436 | 1 962 |

### Scaling vs 1 GPU par taille de prompt

| Input tokens | 2 GPU spread vs 1 GPU | 4 GPU spread vs 1 GPU |
|---|---|---|
| 100 | **0.88×** (-12%) | **0.72×** (-28%) |
| 500 | **0.82×** (-18%) | **0.59×** (-41%) |
| 1 000 | **1.02×** (+2%) | **0.64×** (-36%) |
| 2 000 | **1.04×** (+4%) | **0.63×** (-37%) |
| 4 000 | **1.12×** (+12%) | **0.65×** (-35%) |
| 8 000 | **1.12×** (+12%) | **0.64×** (-36%) |
| 16 000 | **1.10×** (+10%) | **0.63×** (-37%) |

### Analyse — Le croisement 2 GPU spread

Le 2 GPU spread montre un **point de croisement à ~1 000 tokens** :

- **< 1 000 tokens** : 2 GPU spread est **plus lent** que 1 GPU. L'overhead PCIe (latence de synchronisation entre les 2 GPU) domine car il y a peu de données à traiter. Le coût fixe de communication est supérieur au gain de bande passante.

- **≥ 1 000 tokens** : 2 GPU spread devient **plus rapide** que 1 GPU (+4% à +12%). La bande passante mémoire cumulée (2 × 864 Go/s = 1 728 Go/s) commence à compenser l'overhead. Le pic est atteint à 4 000-8 000 tokens avec **3 498 t/s** (+12% vs 3 137 sur 1 GPU).

- **16 000 tokens** : léger recul à +10% — le prefill est déjà compute-bound à cette taille et la double bande passante n'aide plus autant.

### Analyse — Le 4 GPU spread reste toujours derrière

Le 4 GPU spread est **systématiquement 35-41% plus lent** que 1 GPU, quelle que soit la taille du prompt. Contrairement au 2 GPU, il n'y a **aucun point de croisement** — l'overhead de 3 hops PCIe par token ne se rattrape jamais.

Cela confirme que sur PCIe (sans NVLink), il y a un **sweet spot à 2 GPU** pour le prefill des gros contextes, mais au-delà c'est contre-productif.

### TTFT (Time To First Token)

| Input tokens | 1 GPU (ref) | 2 GPU spread | 4 GPU spread |
|---|---|---|---|
| 100 | 0.16 s | 0.16 s | 0.18 s |
| 500 | 0.21 s | 0.24 s | 0.30 s |
| 1 000 | 0.33 s | 0.33 s | 0.47 s |
| 2 000 | 0.54 s | 0.52 s | 0.80 s |
| 4 000 | 0.98 s | 0.88 s | 1.47 s |
| 8 000 | 1.85 s | 1.67 s | 2.85 s |
| 16 000 | 3.61 s | 3.29 s | 5.69 s |

Le TTFT reflète le même comportement : 2 GPU spread est plus rapide à partir de ~2 000 tokens (1.67 s vs 1.85 s à 8K, -10%). Le 4 GPU spread est toujours plus lent (2.85 s vs 1.85 s à 8K, +54%).

---

## 3. Mono-session — Génération ramp-up

Prompt court, sortie croissante.

| Target tokens | 1 GPU (ref) | 2 GPU spread | 4 GPU spread |
|---|---|---|---|
| 50 | 84.36 | 82.76 | 76.99 |
| 200 | 83.08 | 81.54 | 76.02 |
| 500 | 82.85 | 81.32 | 76.10 |
| 1 000 | 82.82 | 81.29 | 76.99 |
| 2 000 | 82.77 | 81.31 | 77.17 |
| 4 000 | 82.79 | 81.34 | 77.21 |

### Analyse génération

| Config | Gen @50 t | Scaling | Perte |
|---|---|---|---|
| 1 GPU (ref) | 84.36 | 1.00× | — |
| 2 GPU spread | 82.76 | **0.98×** | **-1.9%** |
| 4 GPU spread | 76.99 | **0.91×** | **-8.7%** |

**Constat** : La génération token-par-token est par nature séquentielle. Distribuer sur plus de GPU ajoute de la latence de communication PCIe à chaque step. Plus de GPU = plus de hops = plus lent. Le 2 GPU perd ~2%, le 4 GPU perd ~9%.

---

## 4. Concurrence — Résumé par niveau

Prompt ~500 tokens, sortie 50 tokens.

### 1 session

| Config | Gen/sess (t/s) | Throughput (t/s) | VRAM (MiB) |
|---|---|---|---|
| 1 GPU | 84.6 | 84.6 | 20 155 |
| 2 GPU spread | 82.6 | 82.6 | 24 452 |
| 4 GPU spread | 80.0 | 80.0 | 32 650 |

### 2 sessions

| Config | Gen/sess (t/s) | Throughput (t/s) | VRAM (MiB) |
|---|---|---|---|
| 1 GPU | 43.3 | 86.6 | 21 839 |
| 2 GPU spread | 42.6 | 85.2 | 26 554 |
| 4 GPU spread | 38.6 | 77.2 | 35 002 |

### 4 sessions

| Config | Gen/sess (t/s) | Throughput (t/s) | VRAM (MiB) |
|---|---|---|---|
| 1 GPU | 31.5 | 126.1 | 28 345 |
| 2 GPU spread | 30.9 | 123.5 | 33 834 |
| 4 GPU spread | 29.9 | 119.6 | 42 810 |

### 8 sessions

| Config | Gen/sess (t/s) | Throughput (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 GPU | **OOM** | — | >45 000 | CRASH |
| 2 GPU sans spread | 21.7 | 173.5 | 60 672 | OK |
| 4 GPU sans spread | 23.0 | 184.2 | 60 678 | OK |
| **2 GPU spread** | **23.2** | **185.5** | **60 672** | **OK** |
| **4 GPU spread** | **20.7** | **165.4** | **70 674** | **OK** |

### 16 sessions

| Config | Gen/sess (t/s) | Throughput (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 2 GPU spread | **0.3** | **5.6** | 35 346 | **CPU OFFLOAD** |
| 4 GPU spread | **0.4** | **6.0** | 36 220 | **CPU OFFLOAD** |

---

## 5. Concurrence — Détail par session (8 sessions, run médian)

### 2 GPU spread — 8 sessions (Run 2)

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2 424.17 | 18.39 | 50 | 3.191 | 3.196 |
| 2 | 471.58 | 24.08 | 50 | 3.278 | 3.290 |
| 3 | 471.87 | 24.33 | 50 | 3.274 | 3.286 |
| 4 | 472.72 | 24.86 | 50 | 3.272 | 3.283 |
| 5 | 472.16 | 24.59 | 50 | 3.268 | 3.284 |
| 6 | 471.00 | 23.59 | 50 | 3.269 | 3.274 |
| 7 | 471.28 | 23.83 | 50 | 3.268 | 3.276 |
| 8 | 470.70 | 23.35 | 50 | 3.267 | 3.273 |

Throughput total : gen=187.0 t/s, prefill=5 725 t/s
VRAM : GPU0=29 659, GPU1=31 009 MiB (total=60 668 MiB)

**Observation** : Session 1 a un prefill anormalement élevé (2 424 t/s vs ~471 pour les autres) car elle bénéficie du prompt déjà en cache. Sa gen est plus basse (18.4 vs ~24 t/s).

### 4 GPU spread — 8 sessions (Run 2)

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 950.12 | 15.50 | 50 | 3.952 | 3.958 |
| 2 | 326.88 | 23.00 | 50 | 4.032 | 4.041 |
| 3 | 325.45 | 21.87 | 50 | 4.029 | 4.044 |
| 4 | 326.32 | 22.53 | 50 | 4.032 | 4.046 |
| 5 | 947.67 | 15.39 | 50 | 3.946 | 3.956 |
| 6 | 326.60 | 22.76 | 50 | 4.026 | 4.042 |
| 7 | 326.03 | 22.31 | 50 | 4.026 | 4.037 |
| 8 | 325.74 | 22.08 | 50 | 4.026 | 4.031 |

Throughput total : gen=165.4 t/s, prefill=3 855 t/s
VRAM : GPU0=16 203, GPU1=17 995, GPU2=18 401, GPU3=18 075 (total=70 674 MiB)

**Observation** : Forte asymétrie. Sessions 1 et 5 ont un prefill ~3× plus rapide (950 vs 326) mais gen plus basse (15.4 vs ~22 t/s). Le scheduler Ollama ne distribue pas équitablement le travail entre les GPU.

---

## 6. Problème critique : 16 sessions — CPU offloading

À 16 sessions parallèles, sur 2 GPU comme sur 4 GPU, Ollama **recharge le modèle sur GPU 0 seul** (~35 Go) et les autres GPU tombent à 437 MiB (contexte CUDA vide). Le modèle déborde en RAM CPU, ce qui explique les vitesses catastrophiques :

| Config 16 sess | Gen/sess | Wall time | VRAM GPU0 | VRAM GPU1+ |
|---|---|---|---|---|
| 2 GPU spread | 0.3-0.4 t/s | ~290 s | 34 905 | 437 |
| 4 GPU spread | 0.4 t/s | ~300 s | 34 905 | 437 chacun |

**Cause probable** : OLLAMA_NUM_PARALLEL=16 nécessite 16 KV caches simultanés. L'allocation totale dépasse la VRAM cumulée des GPU visibles, Ollama abandonne le spread et recharge le modèle sur un seul GPU avec débordement CPU.

---

## 7. Scaling factor — Synthèse

### Mono-session

| Config | Prefill @500 t | Prefill @8000 t | Gen @50 t |
|---|---|---|---|
| 1 GPU (ref) | 1.00× | 1.00× | 1.00× |
| 2 GPU spread | 0.82× | **1.12×** | 0.98× |
| 4 GPU spread | 0.59× | 0.64× | 0.91× |

Le 2 GPU spread est le seul à dépasser 1 GPU, uniquement en prefill de grands contextes (≥1 000 tokens).

### Throughput total en concurrence

| Config | 1 sess | 4 sess | 8 sess |
|---|---|---|---|
| 1 GPU | 84.6 t/s | 126.1 t/s | OOM |
| 2 GPU spread | 82.6 t/s | 123.5 t/s | **185.5 t/s** |
| 4 GPU spread | 80.0 t/s | 119.6 t/s | **165.4 t/s** |

### Scaling du throughput 8 sessions vs 1 GPU mono

| Config | Throughput 8 sess | vs 1 GPU mono |
|---|---|---|
| 2 GPU spread | 185.5 t/s | **2.19×** |
| 4 GPU spread | 165.4 t/s | **1.95×** |
| 2 GPU sans spread | 173.5 t/s | 2.05× |
| 4 GPU sans spread | 184.2 t/s | 2.19× |

---

## 8. Conclusions

### OLLAMA_SCHED_SPREAD=true — Impact réel

1. **La distribution du modèle fonctionne** : le modèle est bien splitté sur les N GPU visibles, ce qui est vérifié par nvidia-smi.

2. **En mono-session, le résultat dépend de la taille du prompt** :
   - **2 GPU spread** : plus lent à <1 000 tokens (-18%), mais **plus rapide à ≥1 000 tokens** (+4% à +12% en prefill). Le TTFT est meilleur à gros contexte (1.67 s vs 1.85 s à 8K tokens). La génération perd seulement 2%.
   - **4 GPU spread** : toujours plus lent, quelle que soit la taille (-35% à -41% en prefill, -9% en gen). L'overhead de 3 hops PCIe ne se rattrape jamais.
   - La génération (séquentielle, token par token) souffre de la latence PCIe cumulée à chaque step.

3. **Pas de gain significatif en concurrence non plus** :
   - 2 GPU spread (185.5 t/s @ 8 sess) ≈ 2 GPU sans spread (173.5 t/s) — légère amélioration (+7%).
   - 4 GPU spread (165.4 t/s @ 8 sess) < 4 GPU sans spread (184.2 t/s) — **pire** (-10%).
   - Le spread ajoute de l'overhead de communication qui annule le bénéfice de la répartition.

4. **16 sessions : catastrophe** — Ollama recharge le modèle sur un seul GPU et tombe en CPU offloading (~0.4 t/s/session). C'est un bug/limitation du scheduler Ollama.

### Recommandation

**Pour ce serveur (PCIe PHB, pas de NVLink) avec granite4:small-h (19 Go) :**
- **Configuration optimale mono-session : 1 GPU** — toute la bande passante mémoire dédiée, pas d'overhead inter-GPU.
- **Configuration optimale concurrence : 2 GPU sans spread** avec OLLAMA_NUM_PARALLEL=4-8 — les GPU supplémentaires servent de réserve VRAM pour les KV caches, sans pénaliser le compute.
- **OLLAMA_SCHED_SPREAD=true est contre-productif** sur PCIe sans NVLink pour un modèle qui tient sur 1 GPU.

### Quand spread serait utile

Le spread serait pertinent dans ces cas :
- **Modèle trop gros pour 1 GPU** (>45 Go) — obligation de splitter.
- **NVLink disponible** — latence inter-GPU beaucoup plus faible.
- **Très haute concurrence** (>8 sessions) avec un modèle petit et beaucoup de VRAM libre.

---

## 9. Fichiers de données

- `/root/benchmark-granite/phase6_spread_results/2gpu/` — JSON baseline + concurrence 2 GPU
- `/root/benchmark-granite/phase6_spread_results/4gpu/` — JSON baseline + concurrence 4 GPU
- `/root/benchmark-granite/phase6_2gpu_spread_rapport.md` — Rapport détaillé 2 GPU
- `/root/benchmark-granite/phase6_4gpu_spread_rapport.md` — Rapport détaillé 4 GPU
- Scripts : `bench_phase6_spread.py` (paramétrable), `run_phase6_spread.sh`

**Note** : Le test 8 GPU spread n'a pas été exécuté. Compte tenu de la tendance observée (dégradation croissante avec plus de GPU), les résultats attendus seraient encore pires que 4 GPU.
