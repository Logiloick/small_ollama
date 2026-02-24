# Phase 6 — 4 GPU avec OLLAMA_SCHED_SPREAD=true

**Date** : 2026-02-24 11:11:34
**Config** : CUDA_VISIBLE_DEVICES=0,1,2,3, OLLAMA_SCHED_SPREAD=true
**Modèle** : granite4:small-h
**Protocole** : 3 runs par point, médiane reportée

---

## Distribution VRAM après warmup

| GPU | VRAM (MiB) |
|-----|-----------|
| 0 | 6021 |
| 1 | 8933 |
| 2 | 9311 |
| 3 | 9041 |
| **Total** | **33306** |

Modèle distribué sur 4 GPU.

---

## Baseline mono-session — Prefill ramp-up

Sortie fixée à 50 tokens.

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) | Total (s) |
|---|---|---|---|---|
| 100 | 1226.95 | 97.7 | 0.16 | 0.72 |
| 500 | 1942.05 | 97.73 | 0.27 | 0.82 |
| 1000 | 2133.6 | 97.72 | 0.41 | 0.96 |
| 2000 | 2231.36 | 97.73 | 0.7 | 1.26 |
| 4000 | 2276.9 | 97.31 | 1.29 | 1.86 |
| 8000 | 2273.47 | 97.24 | 2.5 | 3.08 |
| 16000 | 2222.96 | 96.34 | 5.02 | 5.63 |

### Comparaison prefill (à ~500 tokens)

| Config | Prefill (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 3120 | 1.00× |
| 4 GPU sans spread | 2971 | 0.95× |
| 4 GPU spread | 1942.05 | 0.62× |

## Baseline mono-session — Génération ramp-up

Prompt court, sortie croissante.

| Target tokens | Tokens réels | Gen (t/s) | Prefill (t/s) | Total (s) |
|---|---|---|---|---|
| 50 | 50 | 93.89 | 988.76 | 0.71 |
| 200 | 200 | 92.67 | 988.93 | 2.45 |
| 500 | 500 | 92.64 | 991.34 | 5.91 |
| 1000 | 802 | 93.93 | 990.71 | 9.23 |
| 2000 | 750 | 93.86 | 988.09 | 8.65 |
| 4000 | 797 | 93.92 | 991.84 | 9.18 |

### Comparaison génération (50 tokens)

| Config | Gen (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 84.24 | 1.00× |
| 4 GPU sans spread | 84.37 | 1.00× |
| 4 GPU spread | 93.89 | 1.11× |

---

## Concurrence — Résumé

Prompt ~500 tokens, sortie 50 tokens, 3 runs par niveau.

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM total (MiB) | Statut |
|---|---|---|---|---|---|
| 1 | 98.2 | 98.2 | — | 33306 | OK |
| 2 | 44.4 | 88.8 | -54.8% | 35666 | OK |
| 4 | 34.3 | 137.3 | -65.0% | 43466 | OK |
| 8 | 24.7 | 197.7 | -74.8% | 71338 | OK |
| 16 | 17.8 | 284.9 | -81.9% | 176248 | OK |

---

## Concurrence — Détail par session

Résultats individuels de chaque session, pour chaque run.

### 1 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1939.87 | 98.19 | 50 | 0.819 | 0.822 |

Throughput total : gen=98.19 t/s, prefill=1939.87 t/s
VRAM total : 33306 MiB
VRAM détail : GPU0=6021, GPU1=8933, GPU2=9311, GPU3=9041, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1941.55 | 98.19 | 50 | 0.818 | 0.821 |

Throughput total : gen=98.19 t/s, prefill=1941.55 t/s
VRAM total : 33306 MiB
VRAM détail : GPU0=6021, GPU1=8933, GPU2=9311, GPU3=9041, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1939.94 | 97.9 | 50 | 0.817 | 0.82 |

Throughput total : gen=97.9 t/s, prefill=1939.94 t/s
VRAM total : 33306 MiB
VRAM détail : GPU0=6021, GPU1=8933, GPU2=9311, GPU3=9041, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 2 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1944.57 | 41.45 | 50 | 1.565 | 1.569 |
| 2 | 1769.14 | 48.22 | 50 | 1.588 | 1.591 |

Throughput total : gen=89.67 t/s, prefill=3713.71 t/s
VRAM total : 35666 MiB
VRAM détail : GPU0=6731, GPU1=9483, GPU2=9865, GPU3=9587, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1947.18 | 40.97 | 50 | 1.562 | 1.566 |
| 2 | 1776.79 | 47.56 | 50 | 1.585 | 1.588 |

Throughput total : gen=88.53 t/s, prefill=3723.97 t/s
VRAM total : 35666 MiB
VRAM détail : GPU0=6731, GPU1=9483, GPU2=9865, GPU3=9587, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1944.1 | 41.08 | 50 | 1.56 | 1.563 |
| 2 | 1770.14 | 47.68 | 50 | 1.571 | 1.574 |

Throughput total : gen=88.76 t/s, prefill=3714.24 t/s
VRAM total : 35666 MiB
VRAM détail : GPU0=6731, GPU1=9483, GPU2=9865, GPU3=9587, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 4 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1934.04 | 27.68 | 50 | 2.227 | 2.231 |
| 2 | 698.35 | 37.44 | 50 | 2.28 | 2.286 |
| 3 | 695.44 | 35.65 | 50 | 2.278 | 2.283 |
| 4 | 696.92 | 36.52 | 50 | 2.278 | 2.281 |

Throughput total : gen=137.29 t/s, prefill=4024.75 t/s
VRAM total : 43458 MiB
VRAM détail : GPU0=8919, GPU1=11351, GPU2=11741, GPU3=11447, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1053.87 | 29.7 | 50 | 2.236 | 2.242 |
| 2 | 1057.46 | 30.29 | 50 | 2.236 | 2.239 |
| 3 | 997.35 | 36.78 | 50 | 2.278 | 2.282 |
| 4 | 994.35 | 35.91 | 50 | 2.278 | 2.283 |

Throughput total : gen=132.68 t/s, prefill=4103.03 t/s
VRAM total : 43466 MiB
VRAM détail : GPU0=8921, GPU1=11353, GPU2=11743, GPU3=11449, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1940.55 | 28.19 | 50 | 2.194 | 2.198 |
| 2 | 703.95 | 38.3 | 50 | 2.243 | 2.251 |
| 3 | 702.44 | 37.34 | 50 | 2.243 | 2.249 |
| 4 | 700.94 | 36.44 | 50 | 2.243 | 2.246 |

Throughput total : gen=140.27 t/s, prefill=4047.88 t/s
VRAM total : 43466 MiB
VRAM détail : GPU0=8921, GPU1=11353, GPU2=11743, GPU3=11449, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 8 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 369.34 | 26.05 | 50 | 3.502 | 3.509 |
| 2 | 371.06 | 28.04 | 50 | 3.502 | 3.51 |
| 3 | 1062.19 | 18.36 | 50 | 3.427 | 3.435 |
| 4 | 1065.73 | 18.59 | 50 | 3.428 | 3.433 |
| 5 | 370.65 | 27.52 | 50 | 3.496 | 3.504 |
| 6 | 368.92 | 25.6 | 50 | 3.497 | 3.501 |
| 7 | 369.77 | 26.52 | 50 | 3.496 | 3.505 |
| 8 | 370.2 | 27.01 | 50 | 3.496 | 3.506 |

Throughput total : gen=197.69 t/s, prefill=4347.86 t/s
VRAM total : 71322 MiB
VRAM détail : GPU0=16365, GPU1=18157, GPU2=18563, GPU3=18237, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 731.0 | 19.53 | 50 | 3.423 | 3.429 |
| 2 | 732.69 | 19.79 | 50 | 3.423 | 3.427 |
| 3 | 441.32 | 25.68 | 50 | 3.488 | 3.492 |
| 4 | 443.12 | 27.08 | 50 | 3.487 | 3.493 |
| 5 | 729.3 | 19.27 | 50 | 3.42 | 3.427 |
| 6 | 443.68 | 27.58 | 50 | 3.484 | 3.488 |
| 7 | 442.53 | 26.59 | 50 | 3.484 | 3.491 |
| 8 | 441.9 | 26.13 | 50 | 3.484 | 3.491 |

Throughput total : gen=191.65 t/s, prefill=4405.54 t/s
VRAM total : 71330 MiB
VRAM détail : GPU0=16367, GPU1=18159, GPU2=18565, GPU3=18239, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 371.7 | 26.29 | 50 | 3.48 | 3.489 |
| 2 | 1060.86 | 18.5 | 50 | 3.407 | 3.413 |
| 3 | 373.36 | 28.26 | 50 | 3.477 | 3.484 |
| 4 | 1064.62 | 18.74 | 50 | 3.405 | 3.409 |
| 5 | 372.97 | 27.74 | 50 | 3.474 | 3.48 |
| 6 | 372.54 | 27.24 | 50 | 3.474 | 3.482 |
| 7 | 372.12 | 26.75 | 50 | 3.474 | 3.484 |
| 8 | 371.29 | 25.82 | 50 | 3.474 | 3.478 |

Throughput total : gen=199.34 t/s, prefill=4359.46 t/s
VRAM total : 71338 MiB
VRAM détail : GPU0=16369, GPU1=18161, GPU2=18567, GPU3=18241, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 16 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 145.72 | 17.02 | 50 | 5.947 | 5.967 |
| 2 | 145.92 | 17.63 | 50 | 5.947 | 5.962 |
| 3 | 146.55 | 19.71 | 50 | 5.945 | 5.956 |
| 4 | 146.61 | 19.98 | 50 | 5.942 | 5.955 |
| 5 | 146.13 | 18.27 | 50 | 5.94 | 5.96 |
| 6 | 145.99 | 17.84 | 50 | 5.94 | 5.946 |
| 7 | 146.35 | 18.97 | 50 | 5.94 | 5.953 |
| 8 | 146.48 | 19.45 | 50 | 5.94 | 5.947 |
| 9 | 146.41 | 19.2 | 50 | 5.938 | 5.947 |
| 10 | 1938.59 | 10.09 | 50 | 5.819 | 5.823 |
| 11 | 146.27 | 18.73 | 50 | 5.936 | 5.942 |
| 12 | 145.78 | 17.22 | 50 | 5.934 | 5.95 |
| 13 | 145.65 | 16.83 | 50 | 5.934 | 5.956 |
| 14 | 146.2 | 18.5 | 50 | 5.934 | 5.952 |
| 15 | 146.06 | 18.05 | 50 | 5.933 | 5.946 |
| 16 | 145.85 | 17.42 | 50 | 5.933 | 5.951 |

Throughput total : gen=284.91 t/s, prefill=4130.56 t/s
VRAM total : 176240 MiB
VRAM détail : GPU0=43555, GPU1=44071, GPU2=44511, GPU3=44103, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 145.92 | 17.53 | 50 | 5.929 | 5.937 |
| 2 | 1943.42 | 10.12 | 50 | 5.81 | 5.814 |
| 3 | 146.67 | 20.08 | 50 | 5.926 | 5.945 |
| 4 | 146.47 | 19.31 | 50 | 5.924 | 5.932 |
| 5 | 146.6 | 19.81 | 50 | 5.924 | 5.94 |
| 6 | 146.26 | 18.6 | 50 | 5.924 | 5.94 |
| 7 | 146.54 | 19.55 | 50 | 5.924 | 5.934 |
| 8 | 146.13 | 18.15 | 50 | 5.921 | 5.931 |
| 9 | 145.73 | 16.94 | 50 | 5.921 | 5.94 |
| 10 | 146.19 | 18.37 | 50 | 5.921 | 5.94 |
| 11 | 146.33 | 18.83 | 50 | 5.919 | 5.94 |
| 12 | 146.4 | 19.06 | 50 | 5.916 | 5.922 |
| 13 | 146.0 | 17.73 | 50 | 5.916 | 5.93 |
| 14 | 145.86 | 17.32 | 50 | 5.916 | 5.924 |
| 15 | 146.06 | 17.94 | 50 | 5.916 | 5.929 |
| 16 | 145.79 | 17.13 | 50 | 5.915 | 5.932 |

Throughput total : gen=286.47 t/s, prefill=4136.37 t/s
VRAM total : 176240 MiB
VRAM détail : GPU0=43555, GPU1=44071, GPU2=44511, GPU3=44103, GPU4=0, GPU5=0, GPU6=0, GPU7=0

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 146.37 | 19.16 | 50 | 5.955 | 5.959 |
| 2 | 1940.26 | 10.08 | 50 | 5.836 | 5.84 |
| 3 | 146.23 | 18.68 | 50 | 5.955 | 5.966 |
| 4 | 145.95 | 17.79 | 50 | 5.953 | 5.967 |
| 5 | 146.3 | 18.92 | 50 | 5.952 | 5.961 |
| 6 | 146.09 | 18.23 | 50 | 5.951 | 5.966 |
| 7 | 146.5 | 19.66 | 50 | 5.95 | 5.971 |
| 8 | 146.57 | 19.92 | 50 | 5.95 | 5.957 |
| 9 | 145.62 | 16.8 | 50 | 5.948 | 5.967 |
| 10 | 146.44 | 19.41 | 50 | 5.946 | 5.965 |
| 11 | 146.02 | 18.01 | 50 | 5.946 | 5.954 |
| 12 | 145.82 | 17.38 | 50 | 5.946 | 5.962 |
| 13 | 146.16 | 18.45 | 50 | 5.943 | 5.955 |
| 14 | 145.88 | 17.59 | 50 | 5.943 | 5.957 |
| 15 | 145.75 | 17.19 | 50 | 5.94 | 5.963 |
| 16 | 145.68 | 16.99 | 50 | 5.938 | 5.947 |

Throughput total : gen=284.26 t/s, prefill=4131.64 t/s
VRAM total : 176248 MiB
VRAM détail : GPU0=43557, GPU1=44073, GPU2=44513, GPU3=44105, GPU4=0, GPU5=0, GPU6=0, GPU7=0

---

## Fichiers de données

- `/root/small_ollama/H100/phase6_spread_results/4gpu/baseline_prefill.json`
- `/root/small_ollama/H100/phase6_spread_results/4gpu/baseline_generation.json`
- `/root/small_ollama/H100/phase6_spread_results/4gpu/concurrence.json`