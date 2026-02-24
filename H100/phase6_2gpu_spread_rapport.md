# Phase 6 — 2 GPU avec OLLAMA_SCHED_SPREAD=true

**Date** : 2026-02-24 11:05:59
**Config** : CUDA_VISIBLE_DEVICES=0,1, OLLAMA_SCHED_SPREAD=true
**Modèle** : granite4:small-h
**Protocole** : 3 runs par point, médiane reportée

---

## Distribution VRAM après warmup

| GPU | VRAM (MiB) |
|-----|-----------|
| 0 | 10687 |
| 1 | 14085 |
| **Total** | **24772** |

Modèle distribué sur 2 GPU.

---

## Baseline mono-session — Prefill ramp-up

Sortie fixée à 50 tokens.

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) | Total (s) |
|---|---|---|---|---|
| 100 | 1399.53 | 103.83 | 0.15 | 0.67 |
| 500 | 2402.01 | 103.72 | 0.23 | 0.75 |
| 1000 | 2966.36 | 103.19 | 0.31 | 0.84 |
| 2000 | 3333.79 | 103.51 | 0.49 | 1.02 |
| 4000 | 3578.09 | 102.7 | 0.85 | 1.39 |
| 8000 | 3642.42 | 102.66 | 1.59 | 2.14 |
| 16000 | 3585.73 | 101.79 | 3.14 | 3.73 |

### Comparaison prefill (à ~500 tokens)

| Config | Prefill (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 3120 | 1.00× |
| 2 GPU sans spread | 2954 | 0.95× |
| 2 GPU spread | 2402.01 | 0.77× |

## Baseline mono-session — Génération ramp-up

Prompt court, sortie croissante.

| Target tokens | Tokens réels | Gen (t/s) | Prefill (t/s) | Total (s) |
|---|---|---|---|---|
| 50 | 50 | 103.51 | 1107.76 | 0.65 |
| 200 | 200 | 102.17 | 1108.81 | 2.24 |
| 500 | 500 | 101.93 | 1107.11 | 5.39 |
| 1000 | 735 | 101.81 | 1110.84 | 7.88 |
| 2000 | 972 | 101.7 | 1105.59 | 10.36 |
| 4000 | 809 | 101.72 | 1107.12 | 8.67 |

### Comparaison génération (50 tokens)

| Config | Gen (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 84.24 | 1.00× |
| 2 GPU sans spread | 84.32 | 1.00× |
| 2 GPU spread | 103.51 | 1.23× |

---

## Concurrence — Résumé

Prompt ~500 tokens, sortie 50 tokens, 3 runs par niveau.

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM total (MiB) | Statut |
|---|---|---|---|---|---|
| 1 | 103.0 | 103.0 | — | 24776 | OK |
| 2 | 47.8 | 95.6 | -53.6% | 26876 | OK |
| 4 | 36.3 | 145.3 | -64.7% | 34156 | OK |
| 8 | 27.4 | 219.6 | -73.3% | 60988 | OK |
| 16 | 18.1 | 289.5 | -82.4% | 155858 | OK |

---

## Concurrence — Détail par session

Résultats individuels de chaque session, pour chaque run.

### 1 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2391.71 | 103.13 | 50 | 0.755 | 0.758 |

Throughput total : gen=103.13 t/s, prefill=2391.71 t/s
VRAM total : 24776 MiB
VRAM détail : GPU0=10689, GPU1=14087, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2389.98 | 102.99 | 50 | 0.757 | 0.761 |

Throughput total : gen=102.99 t/s, prefill=2389.98 t/s
VRAM total : 24776 MiB
VRAM détail : GPU0=10689, GPU1=14087, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2386.86 | 102.69 | 50 | 0.753 | 0.756 |

Throughput total : gen=102.69 t/s, prefill=2386.86 t/s
VRAM total : 24776 MiB
VRAM détail : GPU0=10689, GPU1=14087, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 2 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2201.91 | 49.86 | 50 | 1.466 | 1.47 |
| 2 | 2387.06 | 44.15 | 50 | 1.444 | 1.447 |

Throughput total : gen=94.01 t/s, prefill=4588.97 t/s
VRAM total : 26876 MiB
VRAM détail : GPU0=11819, GPU1=15057, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1504.75 | 49.5 | 50 | 1.384 | 1.388 |
| 2 | 1512.37 | 51.19 | 50 | 1.384 | 1.39 |

Throughput total : gen=100.69 t/s, prefill=3017.12 t/s
VRAM total : 26876 MiB
VRAM détail : GPU0=11819, GPU1=15057, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2205.73 | 50.77 | 50 | 1.445 | 1.449 |
| 2 | 2393.56 | 44.87 | 50 | 1.423 | 1.427 |

Throughput total : gen=95.64 t/s, prefill=4599.29 t/s
VRAM total : 26876 MiB
VRAM détail : GPU0=11819, GPU1=15057, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 4 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 988.19 | 40.16 | 50 | 1.989 | 1.995 |
| 2 | 2379.8 | 32.05 | 50 | 1.939 | 1.943 |
| 3 | 985.3 | 39.15 | 50 | 1.987 | 1.994 |
| 4 | 982.35 | 38.19 | 50 | 1.987 | 1.99 |

Throughput total : gen=149.55 t/s, prefill=5335.64 t/s
VRAM total : 34152 MiB
VRAM détail : GPU0=15617, GPU1=18535, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2387.05 | 31.02 | 50 | 1.993 | 1.996 |
| 2 | 996.53 | 38.77 | 50 | 2.016 | 2.022 |
| 3 | 993.42 | 37.8 | 50 | 2.016 | 2.022 |
| 4 | 990.38 | 36.89 | 50 | 2.015 | 2.018 |

Throughput total : gen=144.48 t/s, prefill=5367.38 t/s
VRAM total : 34156 MiB
VRAM détail : GPU0=15619, GPU1=18537, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 992.24 | 38.95 | 50 | 2.028 | 2.034 |
| 2 | 2374.27 | 31.34 | 50 | 1.977 | 1.981 |
| 3 | 989.16 | 37.99 | 50 | 2.026 | 2.032 |
| 4 | 985.9 | 37.07 | 50 | 2.026 | 2.029 |

Throughput total : gen=145.35 t/s, prefill=5341.57 t/s
VRAM total : 34156 MiB
VRAM détail : GPU0=15619, GPU1=18537, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 8 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 489.61 | 29.79 | 50 | 2.97 | 2.977 |
| 2 | 487.47 | 28.15 | 50 | 2.97 | 2.977 |
| 3 | 485.31 | 26.66 | 50 | 2.967 | 2.972 |
| 4 | 2380.13 | 21.16 | 50 | 2.893 | 2.897 |
| 5 | 488.18 | 28.68 | 50 | 2.964 | 2.977 |
| 6 | 488.9 | 29.22 | 50 | 2.965 | 2.971 |
| 7 | 486.76 | 27.63 | 50 | 2.964 | 2.974 |
| 8 | 486.03 | 27.14 | 50 | 2.964 | 2.975 |

Throughput total : gen=218.43 t/s, prefill=5792.39 t/s
VRAM total : 60988 MiB
VRAM détail : GPU0=29355, GPU1=31633, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2391.64 | 21.13 | 50 | 2.908 | 2.912 |
| 2 | 487.99 | 27.29 | 50 | 2.944 | 2.952 |
| 3 | 489.58 | 28.32 | 50 | 2.944 | 2.947 |
| 4 | 488.87 | 27.8 | 50 | 2.942 | 2.952 |
| 5 | 491.03 | 29.45 | 50 | 2.941 | 2.947 |
| 6 | 491.79 | 30.04 | 50 | 2.94 | 2.948 |
| 7 | 490.31 | 28.88 | 50 | 2.94 | 2.951 |
| 8 | 487.28 | 26.8 | 50 | 2.94 | 2.951 |

Throughput total : gen=219.71 t/s, prefill=5818.49 t/s
VRAM total : 60988 MiB
VRAM détail : GPU0=29355, GPU1=31633, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 487.52 | 27.28 | 50 | 2.962 | 2.967 |
| 2 | 488.26 | 27.77 | 50 | 2.958 | 2.973 |
| 3 | 490.53 | 29.38 | 50 | 2.958 | 2.963 |
| 4 | 2366.87 | 21.27 | 50 | 2.886 | 2.89 |
| 5 | 491.23 | 29.96 | 50 | 2.955 | 2.967 |
| 6 | 486.8 | 26.8 | 50 | 2.956 | 2.964 |
| 7 | 489.04 | 28.29 | 50 | 2.955 | 2.967 |
| 8 | 489.79 | 28.83 | 50 | 2.955 | 2.965 |

Throughput total : gen=219.58 t/s, prefill=5790.04 t/s
VRAM total : 60988 MiB
VRAM détail : GPU0=29355, GPU1=31633, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 16 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2373.79 | 12.68 | 50 | 4.755 | 4.759 |
| 2 | 229.65 | 20.12 | 50 | 4.871 | 4.887 |
| 3 | 229.22 | 19.36 | 50 | 4.869 | 4.881 |
| 4 | 229.77 | 20.39 | 50 | 4.868 | 4.872 |
| 5 | 229.5 | 19.86 | 50 | 4.867 | 4.885 |
| 6 | 229.88 | 20.67 | 50 | 4.864 | 4.88 |
| 7 | 228.6 | 18.43 | 50 | 4.864 | 4.873 |
| 8 | 228.93 | 18.89 | 50 | 4.864 | 4.885 |
| 9 | 229.36 | 19.61 | 50 | 4.862 | 4.87 |
| 10 | 228.28 | 17.99 | 50 | 4.859 | 4.882 |
| 11 | 229.08 | 19.12 | 50 | 4.86 | 4.866 |
| 12 | 228.13 | 17.78 | 50 | 4.859 | 4.873 |
| 13 | 228.77 | 18.65 | 50 | 4.857 | 4.875 |
| 14 | 227.97 | 17.58 | 50 | 4.857 | 4.865 |
| 15 | 227.8 | 17.38 | 50 | 4.856 | 4.868 |
| 16 | 228.45 | 18.21 | 50 | 4.857 | 4.875 |

Throughput total : gen=296.72 t/s, prefill=5807.18 t/s
VRAM total : 155850 MiB
VRAM détail : GPU0=78635, GPU1=77215, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 247.49 | 19.12 | 50 | 4.877 | 4.883 |
| 2 | 248.43 | 20.41 | 50 | 4.877 | 4.884 |
| 3 | 247.31 | 18.88 | 50 | 4.875 | 4.886 |
| 4 | 247.7 | 19.36 | 50 | 4.874 | 4.893 |
| 5 | 246.19 | 17.57 | 50 | 4.872 | 4.886 |
| 6 | 1456.35 | 13.05 | 50 | 4.762 | 4.766 |
| 7 | 248.08 | 19.87 | 50 | 4.873 | 4.892 |
| 8 | 248.27 | 20.13 | 50 | 4.871 | 4.892 |
| 9 | 1449.11 | 12.94 | 50 | 4.76 | 4.765 |
| 10 | 246.38 | 17.77 | 50 | 4.869 | 4.887 |
| 11 | 246.01 | 17.37 | 50 | 4.868 | 4.883 |
| 12 | 246.92 | 18.42 | 50 | 4.867 | 4.871 |
| 13 | 247.88 | 19.62 | 50 | 4.865 | 4.883 |
| 14 | 246.74 | 18.2 | 50 | 4.865 | 4.879 |
| 15 | 246.56 | 17.99 | 50 | 4.865 | 4.871 |
| 16 | 247.12 | 18.65 | 50 | 4.863 | 4.872 |

Throughput total : gen=289.35 t/s, prefill=6366.54 t/s
VRAM total : 155858 MiB
VRAM détail : GPU0=78639, GPU1=77219, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1456.62 | 13.06 | 50 | 4.767 | 4.771 |
| 2 | 246.7 | 18.21 | 50 | 4.877 | 4.888 |
| 3 | 248.23 | 20.14 | 50 | 4.877 | 4.889 |
| 4 | 1448.37 | 12.95 | 50 | 4.764 | 4.77 |
| 5 | 246.9 | 18.44 | 50 | 4.873 | 4.878 |
| 6 | 247.46 | 19.13 | 50 | 4.874 | 4.879 |
| 7 | 245.97 | 17.38 | 50 | 4.872 | 4.885 |
| 8 | 247.64 | 19.38 | 50 | 4.872 | 4.88 |
| 9 | 247.09 | 18.66 | 50 | 4.87 | 4.89 |
| 10 | 247.83 | 19.63 | 50 | 4.87 | 4.879 |
| 11 | 248.02 | 19.88 | 50 | 4.869 | 4.884 |
| 12 | 246.15 | 17.58 | 50 | 4.868 | 4.888 |
| 13 | 248.39 | 20.41 | 50 | 4.865 | 4.874 |
| 14 | 247.28 | 18.89 | 50 | 4.865 | 4.884 |
| 15 | 246.52 | 18.0 | 50 | 4.864 | 4.881 |
| 16 | 246.34 | 17.79 | 50 | 4.864 | 4.878 |

Throughput total : gen=289.53 t/s, prefill=6365.51 t/s
VRAM total : 155858 MiB
VRAM détail : GPU0=78639, GPU1=77219, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

---

## Fichiers de données

- `/root/small_ollama/H100/phase6_spread_results/2gpu/baseline_prefill.json`
- `/root/small_ollama/H100/phase6_spread_results/2gpu/baseline_generation.json`
- `/root/small_ollama/H100/phase6_spread_results/2gpu/concurrence.json`