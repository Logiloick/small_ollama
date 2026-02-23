# Phase 2 — Benchmark baseline (session unique, 1 GPU)

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2)
**GPU** : 1× NVIDIA L40S (GPU 0, CUDA_VISIBLE_DEVICES=0)
**VRAM utilisée** : 20.2 Go / 45 Go
**num_ctx** : 32768 (défaut Ollama pour cette VRAM)
**Méthode** : 3 runs par point, médiane reportée

---

## Test 1 : Montée en puissance PREFILL

Sortie fixée à 50 tokens (num_predict=50), prompt d'entrée croissant.

| Input tokens | Prefill (t/s) | Génération (t/s) | TTFT (s) | Total (s) |
|---|---|---|---|---|
| 106 | 1 591 | 84.26 | 0.16 | 0.78 |
| 377 | 2 952 | 84.19 | 0.21 | 0.84 |
| 720 | 2 934 | 84.12 | 0.33 | 0.96 |
| 1 406 | 3 108 | 84.02 | 0.54 | 1.17 |
| 2 773 | 3 098 | 83.56 | 0.98 | 1.62 |
| 5 508 | 3 137 | 83.32 | 1.85 | 2.50 |
| 10 986 | 3 120 | 81.86 | 3.61 | 4.31 |

### Observations prefill

- Le prefill monte de ~1 600 t/s (106 tokens) à ~3 100 t/s (dès ~500 tokens) puis **plafonne à ~3 100-3 140 t/s**
- Pas de saturation observée jusqu'à ~11K tokens — le prefill reste stable
- Le TTFT croît linéairement avec la taille du prompt
- La vitesse de génération reste stable (~84 → 82 t/s), légère baisse avec les gros contextes

---

## Test 2 : Montée en puissance GÉNÉRATION

Prompt d'entrée court (~25 tokens), sortie croissante (num_predict variable).

| Target tokens | Tokens réels | Génération (t/s) | Prefill (t/s) | Total (s) |
|---|---|---|---|---|
| 50 | 50 | 84.36 | 1 149 | 0.76 |
| 200 | 200 | 83.08 | 1 135 | 2.65 |
| 500 | 500 | 82.85 | 1 137 | 6.42 |
| 1 000 | 751 | 82.82 | 1 132 | 9.54 |
| 2 000 | 837 | 82.77 | 1 135 | 10.66 |
| 4 000 | 881 | 82.79 | 1 152 | 11.22 |

### Observations génération

- La vitesse de génération est **très stable** : 82.7 → 84.4 t/s, quasi constante quelle que soit la longueur
- Le modèle s'arrête naturellement autour de **800-880 tokens** (EOS) même avec num_predict=4000
- Le prefill pour un prompt court est stable à ~1 135-1 150 t/s

---

## Résumé des métriques baseline

| Métrique | Valeur |
|---|---|
| Prefill max | ~3 100-3 140 t/s (plateau dès ~500 tokens d'entrée) |
| Prefill petit prompt | ~1 150-1 590 t/s |
| Génération | ~82.8-84.4 t/s (stable) |
| TTFT (100 tokens) | 0.16 s |
| TTFT (11K tokens) | 3.61 s |
| VRAM | 20.2 Go (stable) |
| GPU | GPU 0 uniquement |

---

## Fichiers de données

- `/root/benchmark-granite/phase2_results/test1_prefill.json`
- `/root/benchmark-granite/phase2_results/test2_generation.json`
- `/root/benchmark-granite/phase2_results/gpu_monitor_baseline.log`
- `/root/benchmark-granite/phase2_results/vmstat_baseline.log`
