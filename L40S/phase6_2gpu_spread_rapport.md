# Phase 6 — 2 GPU avec OLLAMA_SCHED_SPREAD=true

**Date** : 2026-02-23 17:10:13
**Config** : CUDA_VISIBLE_DEVICES=0,1, OLLAMA_SCHED_SPREAD=true
**Modèle** : granite4:small-h
**Protocole** : 3 runs par point, médiane reportée

---

## Distribution VRAM après warmup

| GPU | VRAM (MiB) |
|-----|-----------|
| 0 | 10527 |
| 1 | 13925 |
| **Total** | **24452** |

Modèle distribué sur 2 GPU.

---

## Baseline mono-session — Prefill ramp-up

Sortie fixée à 50 tokens.

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) | Total (s) |
|---|---|---|---|---|
| 100 | 1401.29 | 82.79 | 0.16 | 0.8 |
| 500 | 2431.21 | 82.64 | 0.24 | 0.87 |
| 1000 | 2990.25 | 82.56 | 0.33 | 0.96 |
| 2000 | 3239.86 | 82.39 | 0.52 | 1.16 |
| 4000 | 3478.92 | 82.16 | 0.88 | 1.53 |
| 8000 | 3497.55 | 81.63 | 1.67 | 2.33 |
| 16000 | 3435.83 | 80.5 | 3.29 | 4.0 |

### Comparaison prefill (à ~500 tokens)

| Config | Prefill (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 3120 | 1.00× |
| 2 GPU sans spread | 2954 | 0.95× |
| 2 GPU spread | 2431.21 | 0.78× |

## Baseline mono-session — Génération ramp-up

Prompt court, sortie croissante.

| Target tokens | Tokens réels | Gen (t/s) | Prefill (t/s) | Total (s) |
|---|---|---|---|---|
| 50 | 50 | 82.76 | 1022.4 | 0.78 |
| 200 | 200 | 81.54 | 1029.48 | 2.7 |
| 500 | 500 | 81.32 | 1026.75 | 6.54 |
| 1000 | 944 | 81.29 | 1026.39 | 12.21 |
| 2000 | 799 | 81.31 | 1025.72 | 10.34 |
| 4000 | 955 | 81.34 | 1043.53 | 12.35 |

### Comparaison génération (50 tokens)

| Config | Gen (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 84.24 | 1.00× |
| 2 GPU sans spread | 84.32 | 1.00× |
| 2 GPU spread | 82.76 | 0.98× |

---

## Concurrence — Résumé

Prompt ~500 tokens, sortie 50 tokens, 3 runs par niveau.

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM total (MiB) | Statut |
|---|---|---|---|---|---|
| 1 | 82.6 | 82.6 | — | 24452 | OK |
| 2 | 42.6 | 85.2 | -48.5% | 26554 | OK |
| 4 | 30.9 | 123.5 | -62.6% | 33834 | OK |
| 8 | 23.2 | 185.5 | -71.9% | 60672 | OK |
| 16 | 0.3 | 5.6 | -99.6% | 35346 | OK |

---

## Concurrence — Détail par session

Résultats individuels de chaque session, pour chaque run.

### 1 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2412.69 | 82.64 | 50 | 0.887 | 0.891 |

Throughput total : gen=82.64 t/s, prefill=2412.69 t/s
VRAM total : 24452 MiB
VRAM détail : GPU0=10527, GPU1=13925, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2403.33 | 82.69 | 50 | 0.874 | 0.878 |

Throughput total : gen=82.69 t/s, prefill=2403.33 t/s
VRAM total : 24452 MiB
VRAM détail : GPU0=10527, GPU1=13925, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2413.41 | 82.58 | 50 | 0.878 | 0.881 |

Throughput total : gen=82.58 t/s, prefill=2413.41 t/s
VRAM total : 24452 MiB
VRAM détail : GPU0=10527, GPU1=13925, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 2 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1497.35 | 44.17 | 50 | 1.503 | 1.507 |
| 2 | 1503.7 | 45.04 | 50 | 1.503 | 1.508 |

Throughput total : gen=89.21 t/s, prefill=3001.05 t/s
VRAM total : 26554 MiB
VRAM détail : GPU0=12097, GPU1=14457, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2406.98 | 40.12 | 50 | 1.544 | 1.548 |
| 2 | 2204.61 | 45.07 | 50 | 1.57 | 1.573 |

Throughput total : gen=85.19 t/s, prefill=4611.59 t/s
VRAM total : 26554 MiB
VRAM détail : GPU0=12097, GPU1=14457, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2419.99 | 39.68 | 50 | 1.565 | 1.569 |
| 2 | 2204.46 | 44.5 | 50 | 1.591 | 1.594 |

Throughput total : gen=84.18 t/s, prefill=4624.45 t/s
VRAM total : 26554 MiB
VRAM détail : GPU0=12097, GPU1=14457, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 4 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1498.31 | 28.82 | 50 | 2.168 | 2.173 |
| 2 | 1504.2 | 29.2 | 50 | 2.168 | 2.174 |
| 3 | 1406.39 | 32.98 | 50 | 2.217 | 2.222 |
| 4 | 1401.2 | 32.49 | 50 | 2.215 | 2.219 |

Throughput total : gen=123.49 t/s, prefill=5810.1 t/s
VRAM total : 33834 MiB
VRAM détail : GPU0=15905, GPU1=17929, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1031.99 | 29.99 | 50 | 2.222 | 2.226 |
| 2 | 1027.92 | 29.57 | 50 | 2.222 | 2.227 |
| 3 | 1033.65 | 30.42 | 50 | 2.218 | 2.227 |
| 4 | 2125.62 | 32.57 | 50 | 2.244 | 2.248 |

Throughput total : gen=122.55 t/s, prefill=5219.18 t/s
VRAM total : 33834 MiB
VRAM détail : GPU0=15905, GPU1=17929, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 992.83 | 33.29 | 50 | 2.235 | 2.24 |
| 2 | 987.37 | 32.35 | 50 | 2.234 | 2.241 |
| 3 | 2418.56 | 27.5 | 50 | 2.174 | 2.18 |
| 4 | 990.14 | 32.82 | 50 | 2.231 | 2.235 |

Throughput total : gen=125.96 t/s, prefill=5388.9 t/s
VRAM total : 33834 MiB
VRAM détail : GPU0=15905, GPU1=17929, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 8 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 471.26 | 24.14 | 50 | 3.292 | 3.298 |
| 2 | 470.69 | 23.87 | 50 | 3.29 | 3.298 |
| 3 | 472.44 | 24.71 | 50 | 3.289 | 3.301 |
| 4 | 469.56 | 23.36 | 50 | 3.289 | 3.293 |
| 5 | 470.12 | 23.61 | 50 | 3.289 | 3.3 |
| 6 | 468.99 | 23.11 | 50 | 3.287 | 3.295 |
| 7 | 2413.19 | 18.3 | 50 | 3.198 | 3.203 |
| 8 | 471.86 | 24.42 | 50 | 3.284 | 3.293 |

Throughput total : gen=185.52 t/s, prefill=5708.11 t/s
VRAM total : 60668 MiB
VRAM détail : GPU0=29659, GPU1=31009, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2424.17 | 18.39 | 50 | 3.191 | 3.196 |
| 2 | 471.58 | 24.08 | 50 | 3.278 | 3.29 |
| 3 | 471.87 | 24.33 | 50 | 3.274 | 3.286 |
| 4 | 472.72 | 24.86 | 50 | 3.272 | 3.283 |
| 5 | 472.16 | 24.59 | 50 | 3.268 | 3.284 |
| 6 | 471.0 | 23.59 | 50 | 3.269 | 3.274 |
| 7 | 471.28 | 23.83 | 50 | 3.268 | 3.276 |
| 8 | 470.7 | 23.35 | 50 | 3.267 | 3.273 |

Throughput total : gen=187.02 t/s, prefill=5725.48 t/s
VRAM total : 60668 MiB
VRAM détail : GPU0=29659, GPU1=31009, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 469.73 | 22.58 | 50 | 3.349 | 3.359 |
| 2 | 2420.31 | 18.0 | 50 | 3.261 | 3.266 |
| 3 | 472.27 | 23.63 | 50 | 3.342 | 3.352 |
| 4 | 471.64 | 23.35 | 50 | 3.343 | 3.357 |
| 5 | 470.99 | 23.09 | 50 | 3.343 | 3.353 |
| 6 | 473.42 | 24.14 | 50 | 3.342 | 3.356 |
| 7 | 472.87 | 23.88 | 50 | 3.338 | 3.35 |
| 8 | 470.3 | 22.83 | 50 | 3.338 | 3.342 |

Throughput total : gen=181.5 t/s, prefill=5721.53 t/s
VRAM total : 60672 MiB
VRAM détail : GPU0=29661, GPU1=31011, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 16 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2.28 | 0.4 | 50 | 296.817 | 296.841 |
| 2 | 110.88 | 0.17 | 50 | 291.957 | 291.961 |
| 3 | 2.28 | 0.4 | 50 | 296.811 | 296.828 |
| 4 | 2.28 | 0.4 | 50 | 296.81 | 296.833 |
| 5 | 2.28 | 0.4 | 50 | 296.807 | 296.84 |
| 6 | 2.28 | 0.4 | 50 | 296.808 | 296.817 |
| 7 | 2.28 | 0.4 | 50 | 296.806 | 296.813 |
| 8 | 2.28 | 0.4 | 50 | 296.803 | 296.818 |
| 9 | 2.28 | 0.4 | 50 | 296.805 | 296.821 |
| 10 | 2.28 | 0.4 | 50 | 296.802 | 296.813 |
| 11 | 2.28 | 0.4 | 50 | 296.801 | 296.821 |
| 12 | 2.28 | 0.4 | 50 | 296.8 | 296.824 |
| 13 | 2.28 | 0.4 | 50 | 296.793 | 296.813 |
| 14 | 2.28 | 0.4 | 50 | 296.798 | 296.815 |
| 15 | 2.28 | 0.4 | 50 | 296.793 | 296.818 |
| 16 | 2.28 | 0.4 | 50 | 296.792 | 296.821 |

Throughput total : gen=6.17 t/s, prefill=145.08 t/s
VRAM total : 35342 MiB
VRAM détail : GPU0=34905, GPU1=437, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 14.28 | 0.2 | 50 | 283.113 | 283.124 |
| 2 | 2.84 | 0.4 | 50 | 287.78 | 287.785 |
| 3 | 2.84 | 0.4 | 50 | 287.78 | 287.791 |
| 4 | 2.84 | 0.4 | 50 | 287.779 | 287.793 |
| 5 | 14.28 | 0.2 | 50 | 283.109 | 283.122 |
| 6 | 14.28 | 0.2 | 50 | 283.102 | 283.116 |
| 7 | 2.84 | 0.4 | 50 | 287.774 | 287.783 |
| 8 | 2.84 | 0.39 | 50 | 287.765 | 287.792 |
| 9 | 2.84 | 0.4 | 50 | 287.769 | 287.788 |
| 10 | 2.84 | 0.39 | 50 | 287.768 | 287.781 |
| 11 | 2.84 | 0.39 | 50 | 287.766 | 287.784 |
| 12 | 2.84 | 0.4 | 50 | 287.764 | 287.783 |
| 13 | 2.84 | 0.39 | 50 | 287.764 | 287.771 |
| 14 | 2.84 | 0.4 | 50 | 287.76 | 287.782 |
| 15 | 2.84 | 0.4 | 50 | 287.76 | 287.772 |
| 16 | 14.29 | 0.2 | 50 | 283.092 | 283.096 |

Throughput total : gen=5.56 t/s, prefill=91.21 t/s
VRAM total : 35344 MiB
VRAM détail : GPU0=34907, GPU1=437, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 4.48 | 0.41 | 50 | 274.601 | 274.614 |
| 2 | 5.62 | 0.25 | 50 | 270.445 | 270.451 |
| 3 | 5.62 | 0.25 | 50 | 270.445 | 270.463 |
| 4 | 4.48 | 0.41 | 50 | 274.599 | 274.604 |
| 5 | 5.62 | 0.25 | 50 | 270.443 | 270.451 |
| 6 | 4.48 | 0.41 | 50 | 274.592 | 274.6 |
| 7 | 4.48 | 0.41 | 50 | 274.591 | 274.604 |
| 8 | 5.62 | 0.25 | 50 | 270.437 | 270.452 |
| 9 | 4.48 | 0.41 | 50 | 274.588 | 274.607 |
| 10 | 4.48 | 0.41 | 50 | 274.588 | 274.6 |
| 11 | 5.62 | 0.25 | 50 | 270.429 | 270.452 |
| 12 | 4.48 | 0.41 | 50 | 274.583 | 274.599 |
| 13 | 5.62 | 0.25 | 50 | 270.429 | 270.445 |
| 14 | 5.62 | 0.25 | 50 | 270.43 | 270.452 |
| 15 | 4.48 | 0.41 | 50 | 274.58 | 274.596 |
| 16 | 4.48 | 0.41 | 50 | 274.58 | 274.587 |

Throughput total : gen=5.44 t/s, prefill=79.66 t/s
VRAM total : 35346 MiB
VRAM détail : GPU0=34909, GPU1=437, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

---

## Fichiers de données

- `/root/benchmark-granite/phase6_spread_results/2gpu/baseline_prefill.json`
- `/root/benchmark-granite/phase6_spread_results/2gpu/baseline_generation.json`
- `/root/benchmark-granite/phase6_spread_results/2gpu/concurrence.json`