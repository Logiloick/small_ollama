# RÉCAPITULATIF COMPLET — Benchmark Granite 4.0 Small-H (H100)

**Date** : 2026-02-24
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2, quantisé)
**Serveur** : VM QEMU, 8× NVIDIA H100 80GB HBM3 (80 Go VRAM chacune, 640 Go total, NVLink NV18 full mesh)
**Ollama** : v0.17.0

---

## Serveur (Phase 1)

- **CPU** : 2× Intel Xeon Platinum 8452Y, 128 cores total, pas d'hyperthreading
- **RAM** : 944 Gi, 2 NUMA nodes (0-63, 64-127)
- **GPU** : 8× NVIDIA H100 80GB HBM3, ~3 350 Go/s bande passante mémoire, PCIe Gen5 x16, **NVLink NV18 full mesh** (~900 Go/s bidi par GPU)
- **Stockage** : sda 116 Go (système), sdb 11.6 To (scratch /scratch), pas de NVMe
- **OS** : Ubuntu 24.04.3 LTS, kernel 6.8.0-88-generic, driver NVIDIA 580.95.05, CUDA 13.0
- **Swap** : aucun

---

## Baseline 1 GPU (Phase 2)

Config : CUDA_VISIBLE_DEVICES=0, num_ctx=32768, config par défaut Ollama.
VRAM utilisée : ~20.3 Go sur GPU 0.

### Prefill (sortie fixée à 50 tokens)

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) | vs L40S |
|---|---|---|---|---|
| 106 | 1 491 | 108.08 | 0.15 | 0.96× / **1.30×** |
| 377 | 2 689 | 108.08 | 0.21 | 0.93× / **1.30×** |
| 720 | 2 693 | 107.85 | 0.34 | 0.94× / **1.31×** |
| 1 406 | 2 833 | 107.97 | 0.57 | 0.93× / **1.31×** |
| 2 773 | 2 825 | 107.41 | 1.06 | 0.93× / **1.31×** |
| 5 508 | 2 855 | 107.18 | 2.01 | 0.93× / **1.31×** |
| 10 986 | 2 844 | 106.25 | 3.94 | 0.94× / **1.32×** |

*Colonne "vs L40S" : ratio prefill / ratio gen. Référence L40S : prefill ~3 000 t/s, gen ~82 t/s.*

Prefill plafonne à ~2 850 t/s (légèrement inférieur au L40S ~3 050 t/s — probablement dû à la version Ollama 0.17.0 vs 0.16.3 ou au compute-bound sur H100). **Génération ~108 t/s soit +31% vs L40S (~82 t/s)** — gain direct de la bande passante HBM3.

### Génération (prompt court, sortie croissante)

| Target | Tokens réels | Gen (t/s) | vs L40S |
|---|---|---|---|
| 50 | 50 | 108.11 | **1.32×** |
| 200 | 200 | 106.71 | **1.31×** |
| 500 | 500 | 106.24 | **1.31×** |
| 1 000 | 894 | 106.13 | **1.31×** |
| 2 000 | 866 | 106.21 | — |
| 4 000 | 1 079 | 106.20 | — |

Génération très stable ~106-108 t/s. Le modèle s'arrête naturellement vers 800-1100 tokens (EOS).

---

## Optimisation (Phase 3)

Baseline : prefill=2 691 t/s, gen=105.3 t/s, VRAM=20.3 Go.

### Paramètres testés

| Paramètre | Impact | Meilleure valeur |
|---|---|---|
| **num_batch** | **MAJEUR sur prefill** : 128→1 617, 256→2 020, 512→2 687, 1024→2 694 | 512 (défaut) |
| **num_gpu** | **CRITIQUE** : CPU only=55/2.3, 50% split=370/0.84 (!), 100% GPU=2 675/105 | 999 (tout GPU) |
| num_ctx | Aucun impact perf. VRAM : 19.7→20.3 Go (2K→32K) | 32768 (défaut) |
| use_mmap | Aucun impact | true (défaut) |
| num_thread | Aucun impact (GPU-bound) | auto (défaut) |
| KV cache q8_0 | +3.3% gen (108.94 vs 105.43 t/s) | q8_0 sans FA |
| Flash Attention | Léger gain sur f16, régression sur q8_0/q4_0 | off (défaut) |

**Conclusion : la config par défaut Ollama est quasi-optimale sur 1 GPU H100. KV cache q8_0 offre un petit boost gen (+3%).**
**IMPORTANT : le split CPU/GPU (num_gpu=50%) est catastrophique (gen 0.84 t/s, pire que CPU only 2.28 t/s).**

---

## Concurrence 1 GPU (Phase 4)

Config optimale, OLLAMA_NUM_PARALLEL ajusté.

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégradation | VRAM (MiB) | vs L40S throughput |
|---|---|---|---|---|---|
| 1 | 105.2 | 105.2 | — | 20 315 | **1.24×** |
| 2 | 48.3 | 96.7 | -54.1% | 21 999 | **1.12×** |
| 4 | 36.5 | 145.8 | -65.3% | 28 503 | **1.16×** |
| 8 | 26.7 | 213.9 | -74.6% | 54 053 | **OOM sur L40S** |

**Le H100 gère 8 sessions sur 1 GPU (54 Go VRAM) là où le L40S faisait OOM (>45 Go).** Throughput à 8 sessions : 213.9 t/s.

---

## Multi-GPU AVEC OLLAMA_SCHED_SPREAD=true (Phase 6 spread)

**Config** : OLLAMA_SCHED_SPREAD=true dans systemd. Tests sur 2, 4 et 8 GPU.

### Distribution VRAM — Spread fonctionnel

| Config | Distribution VRAM | Total |
|---|---|---|
| 1 GPU (ref) | GPU0: 20 315 | 20 315 MiB |
| 2 GPU spread | GPU0: 10 687, GPU1: 14 085 | 24 772 MiB |
| 4 GPU spread | GPU0: 5 513, GPU1: 10 185, GPU2: 7 505, GPU3: 9 573 | 32 776 MiB |
| 8 GPU spread | GPU0: 2 857, GPU1: 6 815, GPU2: 6 773, GPU3: 3 887, GPU4: 6 647, GPU5: 6 313, GPU6: 6 705, GPU7: 6 419 | 46 416 MiB |

Le modèle est bien distribué sur tous les GPU.

### Mono-session — Prefill : scaling par taille de prompt

Sortie fixée à 50 tokens, prompt d'entrée croissant.

| Target tokens | 1 GPU (ref) | 2 GPU spread | Scaling | 4 GPU spread | Scaling | 8 GPU spread | Scaling |
|---|---|---|---|---|---|---|---|
| 100 | 1 491 | 1 400 | **0.94×** | 1 126 | **0.76×** | 1 029 | **0.69×** |
| 500 | 2 689 | 2 402 | **0.89×** | 1 789 | **0.67×** | 1 510 | **0.56×** |
| 1 000 | 2 693 | 2 966 | **1.10×** | 1 818 | **0.68×** | 1 552 | **0.58×** |
| 2 000 | 2 833 | 3 334 | **1.18×** | 1 897 | **0.67×** | 1 602 | **0.57×** |
| 4 000 | 2 825 | 3 578 | **1.27×** | 1 903 | **0.67×** | 1 606 | **0.57×** |
| 8 000 | 2 855 | 3 642 | **1.28×** | 1 906 | **0.67×** | 1 603 | **0.56×** |
| 16 000 | 2 844 | 3 586 | **1.26×** | 1 872 | **0.66×** | 1 573 | **0.55×** |

**2 GPU spread** : point de croisement à ~1 000 tokens. Au-dessus, le spread est **+10% à +28% plus rapide** que 1 GPU. Pic à 8K tokens (3 642 t/s vs 2 855 t/s). Gain meilleur que sur L40S (+15% max) grâce au NVLink.

**4 et 8 GPU spread** : toujours derrière 1 GPU (-33% à -45%). Même avec NVLink, la latence inter-GPU cumulée pénalise le prefill pour un seul utilisateur.

### Mono-session — Génération

| Config | Gen @50 (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 108.11 | 1.00× |
| 2 GPU spread | 103.51 | **0.96×** (-4%) |
| 4 GPU spread | 96.26 | **0.89×** (-11%) |
| 8 GPU spread | 87.48 | **0.81×** (-19%) |

La génération dégrade avec plus de GPU (latence NVLink cumulée à chaque token).

### Concurrence — Throughput total gen (t/s)

| Sessions | 1 GPU | 2 GPU spread | 4 GPU spread | 8 GPU spread |
|---|---|---|---|---|
| 1 | 105.2 | 103.0 | 93.0 | 91.4 |
| 2 | 96.7 | 95.6 | 83.6 | 83.9 |
| 4 | 145.8 | 145.3 | 131.5 | 129.1 |
| 8 | 213.9 | 219.6 | 176.1 | 181.5 |
| 16 | — | 289.5 | 261.3 | 267.0 |

**Meilleur throughput à 16 sessions** : 2 GPU spread = 289.5 t/s (le H100 avec 80 Go par GPU supporte 16 sessions sur 2 GPU sans OOM !).

### Concurrence — Gen par session (t/s)

| Sessions | 1 GPU | 2 GPU spread | 4 GPU spread | 8 GPU spread |
|---|---|---|---|---|
| 1 | 105.2 | 103.0 | 93.0 | 91.4 |
| 2 | 48.3 | 47.8 | 41.8 | 42.0 |
| 4 | 36.5 | 36.3 | 32.9 | 32.3 |
| 8 | 26.7 | 27.4 | 22.0 | 22.7 |
| 16 | — | 18.1 | 16.3 | 16.7 |

---

## Comparaison H100 vs L40S — Points clés

| Métrique | L40S | H100 | Ratio | Commentaire |
|---|---|---|---|---|
| Prefill 1 GPU (8K) | 3 056 t/s | 2 855 t/s | 0.93× | H100 légèrement inférieur (version Ollama ?) |
| Gen 1 GPU | 82 t/s | 108 t/s | **1.32×** | Gain direct HBM3 |
| Throughput 4 sess | 126 t/s | 146 t/s | **1.16×** | |
| Throughput 8 sess | OOM | 214 t/s | **∞** | L40S ne supporte pas 8 sess/1 GPU |
| 2 GPU spread prefill (8K) | 3 498 t/s | 3 642 t/s | **1.04×** | NVLink > PCIe |
| 2 GPU spread gen | 82.8 t/s | 103.5 t/s | **1.25×** | |
| 16 sess 2 GPU spread | CPU offload | 289.5 t/s | **∞** | L40S tombait en CPU offload |

### Avantages majeurs du H100

1. **Génération +32%** : HBM3 vs GDDR6 donne un gain direct et constant sur la génération token par token
2. **Capacité VRAM** : 80 Go permet 8 sessions parallèles sur 1 GPU (OOM sur L40S), et 16 sessions sur 2 GPU spread
3. **NVLink pour spread** : le 2 GPU spread gagne +28% prefill (vs +15% sur L40S PCIe) sur gros contextes
4. **Throughput concurrence** : 289.5 t/s à 16 sessions / 2 GPU spread (impossible sur L40S)

### Point inattendu

Le prefill 1 GPU est légèrement inférieur au L40S (2 855 vs 3 056 t/s, -6.6%). Hypothèses : différence de version Ollama (0.17.0 vs 0.16.3), ou le H100 étant compute-bound sur le prefill alors que le L40S est memory-bound.

---

## Fichiers de données

- `phase1_fiche_serveur.md`
- `phase2_results/test1_prefill.json`, `test2_generation.json`
- `phase3_results/phase3_all_results.json`, `phase3_kvcache.json`
- `phase4_results/phase4_all_results.json`
- `phase6_spread_results/2gpu/` (baseline_prefill, baseline_generation, concurrence, summary)
- `phase6_spread_results/4gpu/` (idem)
- `phase6_spread_results/8gpu/` (idem)
- `phase6_2gpu_spread_rapport.md`, `phase6_4gpu_spread_rapport.md`, `phase6_8gpu_spread_rapport.md`
- `phase6_spread_comparatif.md`
- Scripts : `bench_phase2.py`, `bench_phase3.py`, `bench_phase3_kvcache.py`, `bench_phase4.py`, `bench_phase6_spread.py`, `run_phase6_spread.sh`

## Config Ollama actuelle

Service : `/etc/systemd/system/ollama.service`
Override : `/etc/systemd/system/ollama.service.d/gpu.conf` (CUDA_VISIBLE_DEVICES=0)
Modèle : `granite4:small-h` (19 Go) dans `/usr/share/ollama/.ollama/models/`
