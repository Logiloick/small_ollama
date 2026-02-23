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
VRAM utilisée : 20.2 Go sur GPU 0.

### Prefill (sortie fixée à 50 tokens)

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) |
|---|---|---|---|
| 106 | 1 591 | 84.26 | 0.16 |
| 377 | 2 952 | 84.19 | 0.21 |
| 720 | 2 934 | 84.12 | 0.33 |
| 1 406 | 3 108 | 84.02 | 0.54 |
| 2 773 | 3 098 | 83.56 | 0.98 |
| 5 508 | 3 137 | 83.32 | 1.85 |
| 10 986 | 3 120 | 81.86 | 3.61 |

Prefill plafonne à ~3 100-3 140 t/s dès ~500 tokens. TTFT linéaire.

### Génération (prompt court, sortie croissante)

| Target | Tokens réels | Gen (t/s) |
|---|---|---|
| 50 | 50 | 84.36 |
| 200 | 200 | 83.08 |
| 500 | 500 | 82.85 |
| 1 000 | 751 | 82.82 |
| 2 000 | 837 | 82.77 |
| 4 000 | 881 | 82.79 |

Génération très stable ~82.8-84.4 t/s. Le modèle s'arrête naturellement vers 800-880 tokens (EOS).

---

## Optimisation (Phase 3)

Baseline : prefill=2 948 t/s, gen=84.24 t/s, VRAM=20.2 Go.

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

### Mono-session — Spread DÉGRADE les performances

| Config | Prefill @500 (t/s) | Scaling | Gen @50 (t/s) | Scaling |
|---|---|---|---|---|
| 1 GPU (ref) | 2 952 | 1.00× | 84.36 | 1.00× |
| 2 GPU spread | 2 431 | **0.82×** | 82.76 | **0.98×** |
| 4 GPU spread | 1 750 | **0.59×** | 76.99 | **0.91×** |

Le prefill est lourdement pénalisé (0.59× à 4 GPU). La génération perd 2-9%. Cause : overhead PCIe (PHB, pas de NVLink) à chaque synchronisation inter-GPU.

### Concurrence — Comparaison avec et sans spread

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

**OLLAMA_SCHED_SPREAD=true est CONTRE-PRODUCTIF** sur ce serveur (PCIe PHB, pas de NVLink) pour un modèle qui tient sur 1 GPU :

1. **Mono-session** : toujours pire que 1 GPU (-2% à -41% selon métrique et nombre de GPU).
2. **Concurrence** : marginal à 2 GPU (+7% à 8 sess), pire à 4 GPU (-10% à 8 sess).
3. **16 sessions** : impossible (CPU offloading).
4. **Config optimale** : rester sur 2 GPU sans spread avec NUM_PARALLEL=4-8 (GPU supplémentaires = réserve VRAM KV cache).
5. Le spread serait utile avec NVLink ou pour des modèles trop gros pour 1 GPU.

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
