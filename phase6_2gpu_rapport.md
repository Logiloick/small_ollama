# Phase 6 — 2 GPU (CUDA_VISIBLE_DEVICES=0,1)

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2)
**GPU** : 2× NVIDIA L40S (GPU 0 + GPU 1, 90 Go VRAM totale)
**Interconnexion** : PHB (PCIe Host Bridge, pas de NVLink)
**Config** : défaut Ollama, num_ctx=32768

---

## Baseline mono-session (2 GPU)

### Prefill — Montée en puissance

| Input tokens | Prefill 2 GPU (t/s) | Prefill 1 GPU (t/s) | Ratio 2G/1G | Gen 2 GPU (t/s) |
|---|---|---|---|---|
| 106 | 1 590 | 1 591 | 1.00× | 84.36 |
| 377 | 2 954 | 2 952 | 1.00× | 84.32 |
| 720 | 2 938 | 2 934 | 1.00× | 84.22 |
| 1 406 | 3 107 | 3 108 | 1.00× | 84.21 |
| 2 773 | 3 098 | 3 098 | 1.00× | 83.57 |
| 5 508 | 3 131 | 3 137 | 1.00× | 83.43 |
| 10 986 | 3 120 | 3 120 | 1.00× | 82.15 |

### Génération — Montée en puissance

| Target tokens | Tokens réels | Gen 2 GPU (t/s) | Gen 1 GPU (t/s) | Ratio 2G/1G |
|---|---|---|---|---|
| 50 | 50 | 84.53 | 84.36 | 1.00× |
| 200 | 200 | 83.23 | 83.08 | 1.00× |
| 500 | 500 | 83.02 | 82.85 | 1.00× |
| 1 000 | 1 000 | 82.89 | 82.82 | 1.00× |
| 2 000 | 939 | 82.89 | 82.77 | 1.00× |
| 4 000 | 866 | 82.91 | 82.79 | 1.00× |

### Observation baseline

**Aucun gain de performance mono-session avec 2 GPU.** Le ratio est de 1.00× partout. Le modèle de 19 Go tient entièrement sur 1 GPU (45 Go VRAM), donc le 2ème GPU n'apporte rien en mono-session — au contraire, il ajoute un overhead de communication inter-GPU via PCIe.

**VRAM** : 20.2 Go utilisés sur GPU 0 uniquement (le modèle ne se distribue pas sur les 2 GPU en mono-session avec NUM_PARALLEL=1).

---

## Concurrence (2 GPU)

### Résumé par niveau

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM totale (MiB) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 84.6 | 84.6 | — | 20 158 | 0.835 |
| 2 | 43.4 | 86.9 | -48.7% | 21 842 | 1.519 |
| 4 | 32.3 | 129.4 | -61.8% | 28 348 | 2.200 |
| **8** | **21.7** | **173.5** | **-74.4%** | **60 672** | **3.628** |

### Détail par session — 2 sessions

| Session | Prefill (t/s) | Gen (t/s) | Total (s) | Wall (s) |
|---|---|---|---|---|
| 1 | 2 946 | 41.32 | 1.486 | 1.490 |
| 2 | 2 523 | 45.54 | 1.516 | 1.519 |

### Détail par session — 4 sessions

| Session | Prefill (t/s) | Gen (t/s) | Total (s) | Wall (s) |
|---|---|---|---|---|
| 1 | 920 | 34.41 | 2.191 | 2.200 |
| 2 | 915 | 33.34 | 2.190 | 2.196 |
| 3 | 2 941 | 27.75 | 2.134 | 2.139 |
| 4 | 917 | 33.86 | 2.190 | 2.195 |

### Détail par session — 8 sessions

| Session | Prefill (t/s) | Gen (t/s) | Total (s) | Wall (s) |
|---|---|---|---|---|
| 1 | 392 | 21.66 | 3.616 | 3.628 |
| 2 | 394 | 22.94 | 3.616 | 3.624 |
| 3 | 2 102 | 16.57 | 3.525 | 3.530 |
| 4 | 394 | 23.21 | 3.614 | 3.626 |
| 5 | 393 | 22.14 | 3.609 | 3.627 |
| 6 | 393 | 22.67 | 3.608 | 3.619 |
| 7 | 393 | 22.40 | 3.606 | 3.616 |
| 8 | 392 | 21.90 | 3.605 | 3.611 |

---

## Comparaison 1 GPU vs 2 GPU (concurrence)

| Sessions | Gen/sess 1 GPU | Gen/sess 2 GPU | Throughput 1 GPU | Throughput 2 GPU | VRAM 1 GPU | VRAM 2 GPU |
|---|---|---|---|---|---|---|
| 1 | 84.6 | 84.6 | 84.6 | 84.6 | 20 155 | 20 158 |
| 2 | 43.3 | 43.4 | 86.6 | 86.9 | 21 839 | 21 842 |
| 4 | 31.5 | 32.3 | 126.1 | 129.4 | 28 345 | 28 348 |
| **8** | **OOM** | **21.7** | **—** | **173.5** | **>45 Go** | **60 672** |

---

## Observations

1. **Mono-session** : 2 GPU n'apporte aucun gain. Le modèle tient sur 1 GPU, le 2ème est inutile.
2. **Concurrence 1-4 sessions** : performances quasi identiques entre 1 GPU et 2 GPU. Le KV cache des sessions tient encore sur 1 GPU.
3. **8 sessions** : c'est ici que le 2ème GPU fait la différence — **OOM sur 1 GPU, 173.5 t/s de throughput sur 2 GPU**. La VRAM se répartit sur les 2 GPU (60.7 Go total, ~30 Go par GPU).
4. **Asymétrie entre sessions** : une session a systématiquement un prefill très élevé (~2 100-2 900 t/s) mais une génération plus basse (~17-28 t/s). Les autres sont plus homogènes. Probablement lié à l'ordonnancement interne d'Ollama.
5. **Le 2ème GPU sert principalement de réserve VRAM** pour le KV cache des sessions parallèles, pas pour accélérer le calcul.

---

## Fichiers de données

- `/root/benchmark-granite/phase6_2gpu_results/baseline_prefill.json`
- `/root/benchmark-granite/phase6_2gpu_results/baseline_generation.json`
- `/root/benchmark-granite/phase6_2gpu_results/concurrence_2gpu.json`
