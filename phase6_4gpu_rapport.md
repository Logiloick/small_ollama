# Phase 6 — 4 GPU (CUDA_VISIBLE_DEVICES=0,1,2,3)

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2)
**GPU** : 4× NVIDIA L40S (180 Go VRAM totale)
**Config** : défaut Ollama, num_ctx=32768

---

## Baseline mono-session (4 GPU)

### Prefill

| Input tokens | 4 GPU (t/s) | 1 GPU (t/s) | Ratio |
|---|---|---|---|
| 106 | 1 599 | 1 591 | 1.00× |
| 377 | 2 971 | 2 952 | 1.01× |
| 720 | 2 920 | 2 934 | 0.99× |
| 1 406 | 3 111 | 3 108 | 1.00× |
| 2 773 | 3 094 | 3 098 | 1.00× |
| 5 508 | 3 134 | 3 137 | 1.00× |
| 10 986 | 3 117 | 3 120 | 1.00× |

### Génération

| Target | Tokens réels | 4 GPU (t/s) | 1 GPU (t/s) | Ratio |
|---|---|---|---|---|
| 50 | 50 | 84.52 | 84.36 | 1.00× |
| 200 | 200 | 83.34 | 83.08 | 1.00× |
| 500 | 500 | 83.09 | 82.85 | 1.00× |
| 1 000 | 856 | 83.00 | 82.82 | 1.00× |

**Conclusion** : Aucun gain mono-session. Identique à 1 GPU et 2 GPU. Le modèle tient sur 1 GPU (20.2 Go VRAM utilisés sur GPU 0 uniquement).

---

## Concurrence (4 GPU)

### Résumé

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM totale (MiB) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 84.6 | 84.6 | — | 20 164 | 0.838 |
| 2 | 43.5 | 86.9 | -48.6% | 21 850 | 1.521 |
| 4 | 31.7 | 127.0 | -62.5% | 28 354 | 2.186 |
| **8** | **23.0** | **184.2** | **-72.8%** | **60 678** | **3.324** |

### Détail — 8 sessions

| Session | Prefill (t/s) | Gen (t/s) | Total (s) | Wall (s) |
|---|---|---|---|---|
| 1 | 473 | 24.22 | 3.313 | 3.324 |
| 2 | 2 423 | 18.20 | 3.228 | 3.232 |
| 3 | 474 | 24.49 | 3.303 | 3.321 |
| 4 | 472 | 23.70 | 3.304 | 3.317 |
| 5 | 471 | 23.19 | 3.303 | 3.313 |
| 6 | 471 | 23.44 | 3.301 | 3.311 |
| 7 | 470 | 22.95 | 3.304 | 3.312 |
| 8 | 473 | 23.96 | 3.303 | 3.315 |

---

## Comparaison 1 vs 2 vs 4 GPU (8 sessions)

| Métrique | 1 GPU | 2 GPU | 4 GPU |
|---|---|---|---|
| Gen/session (t/s) | OOM | 21.7 | **23.0** |
| Throughput total (t/s) | OOM | 173.5 | **184.2** |
| VRAM totale (MiB) | OOM | 60 672 | 60 678 |
| Wall time (s) | OOM | 3.628 | **3.324** |

**Gain 4 GPU vs 2 GPU à 8 sessions** : +6% throughput, -8% wall time. Modeste.

---

## Observations

1. **Mono-session** : 4 GPU = 2 GPU = 1 GPU. Aucun scaling mono-session.
2. **Concurrence 1-4 sessions** : identique sur 1, 2 et 4 GPU.
3. **8 sessions** : léger gain vs 2 GPU (+6% throughput, wall time -8%). La VRAM totale utilisée est la même (~60 Go), mais répartie sur plus de GPU.
4. **Le modèle reste sur GPU 0** en mono-session (20.2 Go). Les GPU supplémentaires ne sont utilisés que pour le KV cache des sessions parallèles.

---

## Fichiers de données

- `/root/benchmark-granite/phase6_4gpu_results/baseline_prefill.json`
- `/root/benchmark-granite/phase6_4gpu_results/baseline_generation.json`
- `/root/benchmark-granite/phase6_4gpu_results/concurrence_4gpu.json`
