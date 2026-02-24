# RÉCAPITULATIF COMPLET — Benchmark Granite 4.0 Small-H

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2, quantisé)
**Serveur** : VM QEMU, 8× NVIDIA L40S (45 Go VRAM chacune, 360 Go total)
**Ollama** : v0.16.3

---

## Serveur (Phase 1)

- **CPU** : 2× AMD EPYC 7413 24-Core, 64 cores total, pas d'hyperthreading
- **RAM** : 755 Gi DDR4-3200 ECC (48×16 Go), bande passante mesurée : lecture 85.5 Go/s (64 threads), écriture 106.6 Go/s (64 threads)
- **GPU** : 8× NVIDIA L40S, 45 Go GDDR6 ECC, 864 Go/s bande passante mémoire, PCIe Gen4 x16, interconnexion PHB (pas de NVLink)
- **Stockage** : sda 116 Go (système), sdb 11.6 To (scratch), pas de NVMe
- **OS** : Ubuntu 24.04.3 LTS, kernel 6.8.0-88-generic, driver NVIDIA 580.95.05, CUDA 13.0
- **Swap** : aucun

---

## Baseline 1 GPU (Phase 2)

Config : CUDA_VISIBLE_DEVICES=0, num_ctx=32768, config par défaut Ollama.
VRAM utilisée : 20.2 Go sur GPU 0. *Re-benchmarké le 2026-02-24.*

### Prefill (sortie fixée à 50 tokens)

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) |
|---|---|---|---|
| 106 | 1 555 | 82.91 | 0.16 |
| 377 | 2 890 | 82.83 | 0.22 |
| 720 | 2 863 | 82.62 | 0.34 |
| 1 406 | 3 040 | 82.57 | 0.55 |
| 2 773 | 3 022 | 82.22 | 1.01 |
| 5 508 | 3 056 | 81.83 | 1.90 |
| 10 986 | 3 033 | 80.17 | 3.73 |

Prefill plafonne à ~3 000-3 060 t/s dès ~1 400 tokens. TTFT linéaire.

### Génération (prompt court, sortie croissante)

| Target | Tokens réels | Gen (t/s) |
|---|---|---|
| 50 | 50 | 82.07 |
| 200 | 200 | 81.31 |
| 500 | 500 | 81.29 |
| 1 000 | 801 | 81.26 |

Génération très stable ~81.3-82.1 t/s. Le modèle s'arrête naturellement vers 800 tokens (EOS). Test interrompu au-delà de target=1 000 (crash Ollama).

---

## Optimisation (Phase 3)

Baseline : prefill=2 890 t/s, gen=82.83 t/s, VRAM=20.2 Go. *Chiffres Phases 3-4 ci-dessous issus de la session du 23/02 (gen ~84 t/s) ; écart ~2-3% avec le re-benchmark du 24/02 (gen ~82 t/s) dû à la variance inter-session.*

### Paramètres testés

| Paramètre | Impact | Meilleure valeur |
|---|---|---|
| **num_batch** | **MAJEUR sur prefill** : 128→1 781, 256→2 246, 512→2 954, 1024→2 955 | 512 (défaut) |
| **num_gpu** | **CRITIQUE** : CPU only=3.3 gen, 50% split=1.9 gen (!), 100% GPU=84.6 gen | 999 (tout GPU) |
| num_ctx | Aucun impact perf. VRAM : 19.6→20.2 Go | 32768 (défaut) |
| use_mmap | Aucun impact | true (défaut) |
| num_thread | Aucun impact (GPU-bound) | auto (défaut) |
| KV cache (f16/q8_0/q4_0) | Aucun impact perf. q4_0+FA économise ~240 MiB VRAM | f16 (défaut) |
| Flash Attention | Aucun impact perf | off (défaut) |

**Conclusion : la config par défaut Ollama est déjà optimale sur 1 GPU.**
**IMPORTANT : le split CPU/GPU (num_gpu=50%) est catastrophique (pire que CPU only).**

---

## Concurrence 1 GPU (Phase 4)

Config optimale, OLLAMA_NUM_PARALLEL ajusté.

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégradation | VRAM (MiB) |
|---|---|---|---|---|
| 1 | 84.6 | 84.6 | — | 20 155 |
| 2 | 43.3 | 86.6 | -48.6% | 21 839 |
| 4 | 31.5 | 126.1 | -62.6% | 28 345 |
| 8 | **OOM** | — | — | >45 000 |

Détail 4 sessions : gen par session = 29-34 t/s (asymétrique).

---

## Multi-GPU SANS OLLAMA_SCHED_SPREAD (Phase 6 — résultats INVALIDES pour la comparaison)

**ATTENTION** : Ces tests ont été faits SANS `OLLAMA_SCHED_SPREAD=true`. Ollama gardait le modèle sur GPU 0 et n'utilisait les GPU supplémentaires que comme réserve VRAM pour le KV cache. Les résultats mono-session sont identiques à 1 GPU (aucun scaling).

### Mono-session — Toutes configs GPU identiques

| GPU | Prefill (t/s) | Gen (t/s) | VRAM utilisée |
|---|---|---|---|
| 1 | 2 952 | 84.19 | 20 155 (GPU 0) |
| 2 | 2 954 | 84.32 | 20 158 (GPU 0 seul) |
| 4 | 2 971 | 84.37 | 20 164 (GPU 0 seul) |
| 8 | 2 952 | 84.68 | 20 178 (GPU 0 seul) |

### Concurrence 8 sessions

| GPU | Gen/sess (t/s) | Throughput (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 | OOM | — | >45 000 | CRASH |
| 2 | 21.7 | 173.5 | 60 672 | OK |
| 4 | 23.0 | 184.2 | 60 678 | OK |
| 8 | 22.5 | 179.7 | 60 690 | OK |

16 sessions : OOM même sur 8 GPU (tentative d'allouer 137 Go sur CUDA1).

**Conclusion sans spread** : les GPU supplémentaires servent uniquement de réserve VRAM. Pas de scaling des performances. Ollama concentre tout sur GPU 0-1.

---

## Multi-GPU AVEC OLLAMA_SCHED_SPREAD=true (Phase 6 spread)

**Date** : 2026-02-23
**Config** : OLLAMA_SCHED_SPREAD=true dans systemd. Tests sur 2 et 4 GPU.

### Distribution VRAM — Spread fonctionnel

| Config | Distribution VRAM | Total |
|---|---|---|
| 1 GPU (ref) | GPU0: 20 155 | 20 155 MiB |
| 2 GPU spread | GPU0: 10 527, GPU1: 13 925 | 24 452 MiB |
| 4 GPU spread | GPU0: 5 857, GPU1: 8 769, GPU2: 9 147, GPU3: 8 877 | 32 650 MiB |

Le modèle est bien distribué. Surcoût VRAM par GPU supplémentaire (~2-3 Go d'overhead).

### Mono-session — Prefill : scaling par taille de prompt

Sortie fixée à 50 tokens, prompt d'entrée croissant.

| Target tokens | Tokens réels | 1 GPU (ref) | 2 GPU spread | Scaling 2GPU | 4 GPU spread | Scaling 4GPU |
|---|---|---|---|---|---|---|
| 100 | 106 | 1 555 | 1 401 | **0.90×** | 1 138 | **0.73×** |
| 500 | 377 | 2 890 | 2 431 | **0.84×** | 1 750 | **0.61×** |
| 1 000 | 720 | 2 863 | 2 990 | **1.04×** | 1 890 | **0.66×** |
| 2 000 | 1 406 | 3 040 | 3 240 | **1.07×** | 1 965 | **0.65×** |
| 4 000 | 2 773 | 3 022 | 3 479 | **1.15×** | 2 001 | **0.66×** |
| 8 000 | 5 508 | 3 056 | 3 498 | **1.14×** | 1 997 | **0.65×** |
| 16 000 | 10 986 | 3 033 | 3 436 | **1.13×** | 1 962 | **0.65×** |

*Tous les tests utilisent la même fonction `make_prompt()` — les tokens réels sont identiques pour chaque config. 1 GPU re-benchmarké le 2026-02-24.*

**Point de croisement 2 GPU spread à ~1 000 tokens** : en dessous, l'overhead PCIe domine (-10% à -16%). Au-dessus, la bande passante mémoire cumulée (2×864 Go/s) compense et le spread devient **+4% à +15% plus rapide** que 1 GPU. Pic à 4K-8K tokens (3 498 t/s vs 3 022-3 056).

**4 GPU spread : toujours derrière** (-34% à -39%), aucun point de croisement. L'overhead de 3 hops PCIe ne se rattrape jamais.

### Mono-session — Génération

| Config | Gen @50 (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 82.07 | 1.00× |
| 2 GPU spread | 82.76 | **1.01×** (+1%) |
| 4 GPU spread | 76.99 | **0.94×** (-6%) |

*1 GPU re-benchmarké le 2026-02-24. La génération spread est quasi identique à 1 GPU à 2 GPU.*

La génération (séquentielle, token par token) souffre de la latence PCIe cumulée à chaque step.

### Concurrence — Comparaison avec et sans spread

*Valeurs 1 GPU et sans spread issues de la Phase 4/6 (session du 23/02).*

| Config | 1 sess | 4 sess | 8 sess | 16 sess |
|---|---|---|---|---|
| 1 GPU | 84.6 | 126.1 | OOM | — |
| 2 GPU sans spread | 84.3 | — | 173.5 | OOM |
| **2 GPU spread** | **82.6** | **123.5** | **185.5** | **5.6 (CPU offload)** |
| 4 GPU sans spread | 84.4 | — | 184.2 | OOM |
| **4 GPU spread** | **80.0** | **119.6** | **165.4** | **6.0 (CPU offload)** |

**À 8 sessions** : le 2 GPU spread (185.5 t/s) est légèrement meilleur que sans spread (173.5 t/s, +7%). Le 4 GPU spread (165.4 t/s) est pire que sans spread (184.2 t/s, -10%).

**À 16 sessions** : catastrophe systématique — Ollama recharge le modèle sur GPU 0 seul et tombe en CPU offloading (0.3-0.4 t/s/session, ~5 min par requête).

### Détail par session — 8 sessions (run médian)

**2 GPU spread** : Gen par session = 18.4 à 24.9 t/s (session ayant le prompt en cache : prefill rapide mais gen plus lente).

**4 GPU spread** : Gen par session = 14.8 à 23.5 t/s (forte asymétrie, scheduler Ollama non uniforme).

### Conclusion OLLAMA_SCHED_SPREAD

**OLLAMA_SCHED_SPREAD=true** — bilan mitigé sur ce serveur (PCIe PHB, pas de NVLink) :

1. **Mono-session 2 GPU spread** : **bénéfique pour les gros contextes** (prefill +4% à +15% au-dessus de 1 000 tokens), neutre en génération (~+1%). Pénalisant pour les petits prompts (-10% à -16% en dessous de 1 000 tokens).
2. **Mono-session 4 GPU spread** : toujours pire que 1 GPU (-34% à -39% en prefill, -6% en gen). L'overhead de 3 hops PCIe ne se rattrape jamais.
3. **Concurrence** : marginal à 2 GPU (+7% à 8 sess), pire à 4 GPU (-10% à 8 sess).
4. **16 sessions** : impossible (CPU offloading).
5. **Config optimale** : 1 GPU pour petits prompts, 2 GPU spread pour gros contextes (≥1 000 tokens). Au-delà de 2 GPU, le spread est contre-productif sur PCIe sans NVLink.

Détail complet : `phase6_spread_comparatif.md`, rapports par GPU : `phase6_2gpu_spread_rapport.md`, `phase6_4gpu_spread_rapport.md`.

---

## Fichiers de données

- `/root/benchmark-granite/phase1_fiche_serveur.md`
- `/root/benchmark-granite/phase2_rapport.md` + `phase2_results/`
- `/root/benchmark-granite/phase3_rapport.md` + `phase3_results/`
- `/root/benchmark-granite/phase4_rapport.md` + `phase4_results/`
- `/root/benchmark-granite/phase6_2gpu_rapport.md` + `phase6_2gpu_results/`
- `/root/benchmark-granite/phase6_4gpu_rapport.md` + `phase6_4gpu_results/`
- `/root/benchmark-granite/phase6_8gpu_rapport.md` + `phase6_8gpu_results/`
- `/root/benchmark-granite/phase6_2gpu_spread_rapport.md` + `phase6_spread_results/2gpu/`
- `/root/benchmark-granite/phase6_4gpu_spread_rapport.md` + `phase6_spread_results/4gpu/`
- `/root/benchmark-granite/phase6_spread_comparatif.md`
- Scripts : `bench_phase2.py`, `bench_phase3.py`, `bench_phase3_kvcache.py`, `bench_phase4.py`, `bench_phase6_*.py`, `bench_phase6_spread.py`

## Config Ollama actuelle

Service : `/etc/systemd/system/ollama.service`
Override : `/etc/systemd/system/ollama.service.d/gpu.conf`
Modèle : `granite4:small-h` (19 Go) dans `/usr/share/ollama/.ollama/models/`
