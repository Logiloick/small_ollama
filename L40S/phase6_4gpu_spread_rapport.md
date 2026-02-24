# Phase 6 — 4 GPU avec OLLAMA_SCHED_SPREAD=true

**Date** : 2026-02-23 17:32:45
**Config** : CUDA_VISIBLE_DEVICES=0,1,2,3, OLLAMA_SCHED_SPREAD=true
**Modèle** : granite4:small-h
**Protocole** : 3 runs par point, médiane reportée

---

## Distribution VRAM après warmup

| GPU | VRAM (MiB) |
|-----|-----------|
| 0 | 5857 |
| 1 | 8769 |
| 2 | 9147 |
| 3 | 8877 |
| **Total** | **32650** |

Modèle distribué sur 4 GPU.

---

## Baseline mono-session — Prefill ramp-up

Sortie fixée à 50 tokens.

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) | Total (s) |
|---|---|---|---|---|
| 100 | 1138.01 | 79.89 | 0.18 | 0.83 |
| 500 | 1749.72 | 79.92 | 0.3 | 0.96 |
| 1000 | 1890.36 | 79.58 | 0.47 | 1.12 |
| 2000 | 1965.32 | 79.96 | 0.8 | 1.46 |
| 4000 | 2000.63 | 79.59 | 1.47 | 2.14 |
| 8000 | 1997.28 | 79.18 | 2.85 | 3.54 |
| 16000 | 1961.89 | 77.67 | 5.69 | 6.42 |

### Comparaison prefill (à ~500 tokens)

| Config | Prefill (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 3120 | 1.00× |
| 4 GPU sans spread | 2971 | 0.95× |
| 4 GPU spread | 1749.72 | 0.56× |

## Baseline mono-session — Génération ramp-up

Prompt court, sortie croissante.

| Target tokens | Tokens réels | Gen (t/s) | Prefill (t/s) | Total (s) |
|---|---|---|---|---|
| 50 | 50 | 76.99 | 872.04 | 0.83 |
| 200 | 200 | 76.02 | 870.39 | 2.89 |
| 500 | 500 | 76.1 | 880.92 | 6.98 |
| 1000 | 757 | 76.99 | 869.39 | 10.33 |
| 2000 | 927 | 77.17 | 874.64 | 12.59 |
| 4000 | 947 | 77.21 | 876.51 | 12.86 |

### Comparaison génération (50 tokens)

| Config | Gen (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 84.24 | 1.00× |
| 4 GPU sans spread | 84.37 | 1.00× |
| 4 GPU spread | 76.99 | 0.91× |

---

## Concurrence — Résumé

Prompt ~500 tokens, sortie 50 tokens, 3 runs par niveau.

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM total (MiB) | Statut |
|---|---|---|---|---|---|
| 1 | 80.0 | 80.0 | — | 32650 | OK |
| 2 | 38.6 | 77.2 | -51.8% | 35002 | OK |
| 4 | 29.9 | 119.6 | -62.6% | 42810 | OK |
| 8 | 20.7 | 165.4 | -74.2% | 70674 | OK |
| 16 | 0.4 | 6.0 | -99.5% | 36220 | OK |

---

## Concurrence — Détail par session

Résultats individuels de chaque session, pour chaque run.

### 1 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1746.86 | 80.04 | 50 | 0.958 | 0.962 |

Throughput total : gen=80.04 t/s, prefill=1746.86 t/s
VRAM total : 32650 MiB
VRAM détail : GPU0=5857, GPU1=8769, GPU2=9147, GPU3=8877, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1757.72 | 80.09 | 50 | 0.959 | 0.964 |

Throughput total : gen=80.09 t/s, prefill=1757.72 t/s
VRAM total : 32650 MiB
VRAM détail : GPU0=5857, GPU1=8769, GPU2=9147, GPU3=8877, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1750.98 | 79.32 | 50 | 0.963 | 0.967 |

Throughput total : gen=79.32 t/s, prefill=1750.98 t/s
VRAM total : 32650 MiB
VRAM détail : GPU0=5857, GPU1=8769, GPU2=9147, GPU3=8877, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 2 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 712.21 | 39.7 | 50 | 1.962 | 1.969 |
| 2 | 710.73 | 39.0 | 50 | 1.961 | 1.965 |

Throughput total : gen=78.7 t/s, prefill=1422.94 t/s
VRAM total : 35002 MiB
VRAM détail : GPU0=6565, GPU1=9317, GPU2=9699, GPU3=9421, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 714.77 | 38.25 | 50 | 1.959 | 1.967 |
| 2 | 716.23 | 38.91 | 50 | 1.959 | 1.963 |

Throughput total : gen=77.16 t/s, prefill=1431.0 t/s
VRAM total : 35002 MiB
VRAM détail : GPU0=6565, GPU1=9317, GPU2=9699, GPU3=9421, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1358.73 | 33.69 | 50 | 1.905 | 1.909 |
| 2 | 1263.45 | 40.96 | 50 | 1.933 | 1.936 |

Throughput total : gen=74.65 t/s, prefill=2622.18 t/s
VRAM total : 35002 MiB
VRAM détail : GPU0=6565, GPU1=9317, GPU2=9699, GPU3=9421, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 4 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 625.34 | 32.59 | 50 | 2.554 | 2.56 |
| 2 | 623.2 | 31.61 | 50 | 2.552 | 2.557 |
| 3 | 624.28 | 32.09 | 50 | 2.552 | 2.559 |
| 4 | 1752.47 | 24.13 | 50 | 2.493 | 2.496 |

Throughput total : gen=120.42 t/s, prefill=3625.29 t/s
VRAM total : 42802 MiB
VRAM détail : GPU0=8755, GPU1=11187, GPU2=11577, GPU3=11283, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 624.8 | 31.09 | 50 | 2.574 | 2.578 |
| 2 | 625.84 | 31.52 | 50 | 2.574 | 2.579 |
| 3 | 1753.44 | 23.8 | 50 | 2.511 | 2.517 |
| 4 | 626.91 | 31.98 | 50 | 2.57 | 2.576 |

Throughput total : gen=118.39 t/s, prefill=3630.99 t/s
VRAM total : 42810 MiB
VRAM détail : GPU0=8757, GPU1=11189, GPU2=11579, GPU3=11285, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1754.69 | 23.98 | 50 | 2.496 | 2.501 |
| 2 | 623.49 | 31.88 | 50 | 2.553 | 2.559 |
| 3 | 624.53 | 32.34 | 50 | 2.555 | 2.559 |
| 4 | 622.43 | 31.44 | 50 | 2.553 | 2.559 |

Throughput total : gen=119.64 t/s, prefill=3625.14 t/s
VRAM total : 42810 MiB
VRAM détail : GPU0=8757, GPU1=11189, GPU2=11579, GPU3=11285, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 8 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 325.68 | 22.2 | 50 | 4.075 | 4.085 |
| 2 | 949.38 | 15.38 | 50 | 3.988 | 3.998 |
| 3 | 946.68 | 15.26 | 50 | 3.989 | 3.996 |
| 4 | 324.86 | 21.5 | 50 | 4.075 | 4.086 |
| 5 | 325.96 | 22.45 | 50 | 4.073 | 4.083 |
| 6 | 325.41 | 21.96 | 50 | 4.068 | 4.085 |
| 7 | 326.22 | 22.71 | 50 | 4.068 | 4.074 |
| 8 | 325.13 | 21.73 | 50 | 4.068 | 4.072 |

Throughput total : gen=163.19 t/s, prefill=3849.32 t/s
VRAM total : 70674 MiB
VRAM détail : GPU0=16203, GPU1=17995, GPU2=18401, GPU3=18075, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 950.12 | 15.5 | 50 | 3.952 | 3.958 |
| 2 | 326.88 | 23.0 | 50 | 4.032 | 4.041 |
| 3 | 325.45 | 21.87 | 50 | 4.029 | 4.044 |
| 4 | 326.32 | 22.53 | 50 | 4.032 | 4.046 |
| 5 | 947.67 | 15.39 | 50 | 3.946 | 3.956 |
| 6 | 326.6 | 22.76 | 50 | 4.026 | 4.042 |
| 7 | 326.03 | 22.31 | 50 | 4.026 | 4.037 |
| 8 | 325.74 | 22.08 | 50 | 4.026 | 4.031 |

Throughput total : gen=165.44 t/s, prefill=3854.81 t/s
VRAM total : 70674 MiB
VRAM détail : GPU0=16203, GPU1=17995, GPU2=18401, GPU3=18075, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 281.1 | 23.51 | 50 | 4.014 | 4.024 |
| 2 | 280.13 | 22.52 | 50 | 4.011 | 4.028 |
| 3 | 280.39 | 22.75 | 50 | 4.009 | 4.026 |
| 4 | 280.88 | 23.25 | 50 | 4.006 | 4.024 |
| 5 | 280.64 | 22.99 | 50 | 4.008 | 4.018 |
| 6 | 279.9 | 22.29 | 50 | 4.006 | 4.014 |
| 7 | 279.68 | 22.06 | 50 | 4.006 | 4.018 |
| 8 | 1752.02 | 14.82 | 50 | 3.913 | 3.918 |

Throughput total : gen=174.19 t/s, prefill=3714.74 t/s
VRAM total : 70674 MiB
VRAM détail : GPU0=16203, GPU1=17995, GPU2=18401, GPU3=18075, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 16 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2.85 | 0.4 | 50 | 273.236 | 273.248 |
| 2 | 27.06 | 0.2 | 50 | 268.176 | 268.181 |
| 3 | 2.85 | 0.4 | 50 | 273.235 | 273.241 |
| 4 | 2.85 | 0.4 | 50 | 273.225 | 273.25 |
| 5 | 2.85 | 0.4 | 50 | 273.225 | 273.242 |
| 6 | 2.85 | 0.4 | 50 | 273.224 | 273.233 |
| 7 | 2.85 | 0.4 | 50 | 273.227 | 273.24 |
| 8 | 27.06 | 0.2 | 50 | 268.168 | 268.176 |
| 9 | 2.85 | 0.4 | 50 | 273.223 | 273.239 |
| 10 | 2.85 | 0.4 | 50 | 273.22 | 273.238 |
| 11 | 2.85 | 0.4 | 50 | 273.222 | 273.241 |
| 12 | 2.85 | 0.4 | 50 | 273.22 | 273.238 |
| 13 | 2.85 | 0.4 | 50 | 273.218 | 273.241 |
| 14 | 2.85 | 0.4 | 50 | 273.214 | 273.224 |
| 15 | 2.85 | 0.4 | 50 | 273.215 | 273.236 |
| 16 | 27.06 | 0.2 | 50 | 268.155 | 268.162 |

Throughput total : gen=5.8 t/s, prefill=118.23 t/s
VRAM total : 36220 MiB
VRAM détail : GPU0=34909, GPU1=437, GPU2=437, GPU3=437, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2.33 | 0.42 | 50 | 301.035 | 301.055 |
| 2 | 20.78 | 0.18 | 50 | 296.659 | 296.676 |
| 3 | 20.78 | 0.18 | 50 | 296.666 | 296.672 |
| 4 | 20.78 | 0.18 | 50 | 296.664 | 296.675 |
| 5 | 2.33 | 0.42 | 50 | 301.024 | 301.053 |
| 6 | 2.33 | 0.42 | 50 | 301.026 | 301.04 |
| 7 | 2.33 | 0.42 | 50 | 301.027 | 301.042 |
| 8 | 2.33 | 0.42 | 50 | 301.024 | 301.038 |
| 9 | 2.33 | 0.42 | 50 | 301.023 | 301.028 |
| 10 | 2.33 | 0.42 | 50 | 301.022 | 301.036 |
| 11 | 2.33 | 0.42 | 50 | 301.02 | 301.039 |
| 12 | 2.33 | 0.42 | 50 | 301.014 | 301.025 |
| 13 | 2.33 | 0.42 | 50 | 301.014 | 301.038 |
| 14 | 2.33 | 0.42 | 50 | 301.014 | 301.039 |
| 15 | 2.33 | 0.42 | 50 | 301.013 | 301.034 |
| 16 | 2.33 | 0.42 | 50 | 301.013 | 301.022 |

Throughput total : gen=6.0 t/s, prefill=92.63 t/s
VRAM total : 36220 MiB
VRAM détail : GPU0=34909, GPU1=437, GPU2=437, GPU3=437, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1.95 | 0.42 | 50 | 323.703 | 323.724 |
| 2 | 36.77 | 0.16 | 50 | 318.881 | 318.887 |
| 3 | 1.95 | 0.42 | 50 | 323.695 | 323.722 |
| 4 | 1.95 | 0.42 | 50 | 323.698 | 323.717 |
| 5 | 36.77 | 0.16 | 50 | 318.876 | 318.885 |
| 6 | 1.95 | 0.42 | 50 | 323.696 | 323.72 |
| 7 | 1.95 | 0.42 | 50 | 323.693 | 323.711 |
| 8 | 1.95 | 0.42 | 50 | 323.695 | 323.713 |
| 9 | 1.95 | 0.42 | 50 | 323.686 | 323.705 |
| 10 | 1.95 | 0.42 | 50 | 323.689 | 323.697 |
| 11 | 1.95 | 0.42 | 50 | 323.684 | 323.695 |
| 12 | 1.95 | 0.42 | 50 | 323.685 | 323.708 |
| 13 | 1.95 | 0.42 | 50 | 323.681 | 323.699 |
| 14 | 1.95 | 0.42 | 50 | 323.68 | 323.691 |
| 15 | 1.95 | 0.42 | 50 | 323.68 | 323.685 |
| 16 | 1.95 | 0.42 | 50 | 323.68 | 323.691 |

Throughput total : gen=6.2 t/s, prefill=100.84 t/s
VRAM total : 36220 MiB
VRAM détail : GPU0=34909, GPU1=437, GPU2=437, GPU3=437, GPU4=0, GPU5=0, GPU6=0, GPU7=0

---

## Fichiers de données

- `/root/benchmark-granite/phase6_spread_results/4gpu/baseline_prefill.json`
- `/root/benchmark-granite/phase6_spread_results/4gpu/baseline_generation.json`
- `/root/benchmark-granite/phase6_spread_results/4gpu/concurrence.json`