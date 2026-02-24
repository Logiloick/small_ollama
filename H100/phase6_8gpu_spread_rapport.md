# Phase 6 — 8 GPU avec OLLAMA_SCHED_SPREAD=true

**Date** : 2026-02-24 11:18:37
**Config** : CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7, OLLAMA_SCHED_SPREAD=true
**Modèle** : granite4:small-h
**Protocole** : 3 runs par point, médiane reportée

---

## Distribution VRAM après warmup

| GPU | VRAM (MiB) |
|-----|-----------|
| 0 | 2857 |
| 1 | 6815 |
| 2 | 6773 |
| 3 | 3887 |
| 4 | 6647 |
| 5 | 6313 |
| 6 | 6705 |
| 7 | 6419 |
| **Total** | **46416** |

Modèle distribué sur 8 GPU.

---

## Baseline mono-session — Prefill ramp-up

Sortie fixée à 50 tokens.

| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) | Total (s) |
|---|---|---|---|---|
| 100 | 1029.34 | 91.48 | 0.18 | 0.77 |
| 500 | 1510.35 | 91.7 | 0.33 | 0.91 |
| 1000 | 1552.41 | 91.62 | 0.54 | 1.12 |
| 2000 | 1602.34 | 91.66 | 0.95 | 1.54 |
| 4000 | 1605.72 | 91.32 | 1.8 | 2.4 |
| 8000 | 1602.89 | 91.28 | 3.52 | 4.13 |
| 16000 | 1573.15 | 90.55 | 7.06 | 7.71 |

### Comparaison prefill (à ~500 tokens)

| Config | Prefill (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 3120 | 1.00× |
| 8 GPU sans spread | 2952 | 0.95× |
| 8 GPU spread | 1510.35 | 0.48× |

## Baseline mono-session — Génération ramp-up

Prompt court, sortie croissante.

| Target tokens | Tokens réels | Gen (t/s) | Prefill (t/s) | Total (s) |
|---|---|---|---|---|
| 50 | 50 | 87.48 | 854.37 | 0.76 |
| 200 | 200 | 86.13 | 855.12 | 2.61 |
| 500 | 500 | 86.35 | 854.03 | 6.3 |
| 1000 | 772 | 87.62 | 854.78 | 9.48 |
| 2000 | 931 | 88.08 | 852.09 | 11.34 |
| 4000 | 969 | 88.14 | 853.33 | 11.85 |

### Comparaison génération (50 tokens)

| Config | Gen (t/s) | Scaling |
|---|---|---|
| 1 GPU (ref) | 84.24 | 1.00× |
| 8 GPU sans spread | 84.68 | 1.01× |
| 8 GPU spread | 87.48 | 1.04× |

---

## Concurrence — Résumé

Prompt ~500 tokens, sortie 50 tokens, 3 runs par niveau.

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM total (MiB) | Statut |
|---|---|---|---|---|---|
| 1 | 91.4 | 91.4 | — | 46464 | OK |
| 2 | 42.0 | 83.9 | -54.1% | 48832 | OK |
| 4 | 32.3 | 129.1 | -64.7% | 56666 | OK |
| 8 | 22.7 | 181.5 | -75.2% | 84554 | OK |
| 16 | 16.7 | 267.0 | -81.7% | 189518 | OK |

---

## Concurrence — Détail par session

Résultats individuels de chaque session, pour chaque run.

### 1 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1504.21 | 91.4 | 50 | 0.914 | 0.918 |

Throughput total : gen=91.4 t/s, prefill=1504.21 t/s
VRAM total : 46464 MiB
VRAM détail : GPU0=2869, GPU1=6815, GPU2=6785, GPU3=3887, GPU4=6647, GPU5=6325, GPU6=6705, GPU7=6431

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1508.65 | 91.35 | 50 | 0.915 | 0.918 |

Throughput total : gen=91.35 t/s, prefill=1508.65 t/s
VRAM total : 46464 MiB
VRAM détail : GPU0=2869, GPU1=6815, GPU2=6785, GPU3=3887, GPU4=6647, GPU5=6325, GPU6=6705, GPU7=6431

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1507.69 | 91.37 | 50 | 0.912 | 0.916 |

Throughput total : gen=91.37 t/s, prefill=1507.69 t/s
VRAM total : 46464 MiB
VRAM détail : GPU0=2869, GPU1=6815, GPU2=6785, GPU3=3887, GPU4=6647, GPU5=6325, GPU6=6705, GPU7=6431

### 2 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1497.96 | 37.99 | 50 | 1.724 | 1.729 |
| 2 | 1388.8 | 45.93 | 50 | 1.749 | 1.752 |

Throughput total : gen=83.92 t/s, prefill=2886.76 t/s
VRAM total : 48816 MiB
VRAM détail : GPU0=2885, GPU1=7503, GPU2=6809, GPU3=4419, GPU4=7175, GPU5=6345, GPU6=7233, GPU7=6447

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1504.82 | 38.05 | 50 | 1.715 | 1.719 |
| 2 | 1392.76 | 45.95 | 50 | 1.74 | 1.743 |

Throughput total : gen=84.0 t/s, prefill=2897.58 t/s
VRAM total : 48832 MiB
VRAM détail : GPU0=2887, GPU1=7505, GPU2=6811, GPU3=4421, GPU4=7177, GPU5=6347, GPU6=7235, GPU7=6449

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1509.64 | 38.01 | 50 | 1.714 | 1.718 |
| 2 | 1391.93 | 45.91 | 50 | 1.74 | 1.743 |

Throughput total : gen=83.92 t/s, prefill=2901.57 t/s
VRAM total : 48832 MiB
VRAM détail : GPU0=2887, GPU1=7505, GPU2=6811, GPU3=4421, GPU4=7177, GPU5=6347, GPU6=7235, GPU7=6449

### 4 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 503.55 | 34.86 | 50 | 2.616 | 2.621 |
| 2 | 504.4 | 35.73 | 50 | 2.616 | 2.622 |
| 3 | 502.68 | 34.04 | 50 | 2.614 | 2.618 |
| 4 | 1502.9 | 24.1 | 50 | 2.557 | 2.562 |

Throughput total : gen=128.73 t/s, prefill=3013.53 t/s
VRAM total : 56650 MiB
VRAM détail : GPU0=2423, GPU1=9707, GPU2=7317, GPU3=6255, GPU4=9003, GPU5=6395, GPU6=9061, GPU7=6489

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1511.96 | 24.18 | 50 | 2.542 | 2.546 |
| 2 | 506.74 | 34.96 | 50 | 2.596 | 2.599 |
| 3 | 507.59 | 35.83 | 50 | 2.594 | 2.6 |
| 4 | 505.89 | 34.16 | 50 | 2.594 | 2.6 |

Throughput total : gen=129.13 t/s, prefill=3032.18 t/s
VRAM total : 56650 MiB
VRAM détail : GPU0=2423, GPU1=9707, GPU2=7317, GPU3=6255, GPU4=9003, GPU5=6395, GPU6=9061, GPU7=6489

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 506.48 | 34.99 | 50 | 2.608 | 2.614 |
| 2 | 1509.33 | 24.18 | 50 | 2.551 | 2.556 |
| 3 | 505.69 | 34.18 | 50 | 2.605 | 2.61 |
| 4 | 507.28 | 35.83 | 50 | 2.605 | 2.613 |

Throughput total : gen=129.18 t/s, prefill=3028.78 t/s
VRAM total : 56666 MiB
VRAM détail : GPU0=2425, GPU1=9709, GPU2=7319, GPU3=6257, GPU4=9005, GPU5=6397, GPU6=9063, GPU7=6491

### 8 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 519.73 | 16.81 | 50 | 4.098 | 4.105 |
| 2 | 315.56 | 25.54 | 50 | 4.167 | 4.17 |
| 3 | 315.25 | 25.09 | 50 | 4.165 | 4.172 |
| 4 | 517.97 | 16.42 | 50 | 4.095 | 4.104 |
| 5 | 518.83 | 16.61 | 50 | 4.093 | 4.1 |
| 6 | 315.85 | 26.0 | 50 | 4.163 | 4.17 |
| 7 | 314.94 | 24.66 | 50 | 4.161 | 4.167 |
| 8 | 314.64 | 24.25 | 50 | 4.162 | 4.169 |

Throughput total : gen=175.38 t/s, prefill=3132.77 t/s
VRAM total : 84538 MiB
VRAM détail : GPU0=1955, GPU1=17073, GPU2=7957, GPU3=12997, GPU4=15729, GPU5=6481, GPU6=15787, GPU7=6559

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1503.2 | 14.52 | 50 | 4.079 | 4.083 |
| 2 | 225.3 | 24.94 | 50 | 4.159 | 4.169 |
| 3 | 225.95 | 26.8 | 50 | 4.158 | 4.165 |
| 4 | 225.78 | 26.3 | 50 | 4.156 | 4.163 |
| 5 | 224.98 | 24.12 | 50 | 4.153 | 4.165 |
| 6 | 225.14 | 24.52 | 50 | 4.153 | 4.16 |
| 7 | 225.46 | 25.37 | 50 | 4.153 | 4.157 |
| 8 | 225.62 | 25.83 | 50 | 4.153 | 4.165 |

Throughput total : gen=192.4 t/s, prefill=3081.43 t/s
VRAM total : 84554 MiB
VRAM détail : GPU0=1957, GPU1=17075, GPU2=7959, GPU3=12999, GPU4=15731, GPU5=6483, GPU6=15789, GPU7=6561

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 775.26 | 15.53 | 50 | 4.11 | 4.115 |
| 2 | 262.39 | 24.87 | 50 | 4.185 | 4.195 |
| 3 | 773.97 | 15.35 | 50 | 4.108 | 4.112 |
| 4 | 263.03 | 26.24 | 50 | 4.181 | 4.189 |
| 5 | 262.83 | 25.77 | 50 | 4.182 | 4.187 |
| 6 | 261.95 | 24.03 | 50 | 4.18 | 4.188 |
| 7 | 262.17 | 24.44 | 50 | 4.18 | 4.189 |
| 8 | 262.61 | 25.31 | 50 | 4.179 | 4.182 |

Throughput total : gen=181.54 t/s, prefill=3124.21 t/s
VRAM total : 84554 MiB
VRAM détail : GPU0=1957, GPU1=17075, GPU2=7959, GPU3=12999, GPU4=15731, GPU5=6483, GPU6=15789, GPU7=6561

### 16 session(s) simultanée(s)

**Run 1**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 102.96 | 16.29 | 50 | 7.236 | 7.245 |
| 2 | 1489.17 | 8.08 | 50 | 7.111 | 7.114 |
| 3 | 103.35 | 18.78 | 50 | 7.235 | 7.247 |
| 4 | 103.06 | 16.85 | 50 | 7.234 | 7.241 |
| 5 | 102.93 | 16.11 | 50 | 7.233 | 7.238 |
| 6 | 103.26 | 18.08 | 50 | 7.231 | 7.253 |
| 7 | 103.16 | 17.44 | 50 | 7.23 | 7.244 |
| 8 | 103.22 | 17.86 | 50 | 7.229 | 7.241 |
| 9 | 103.32 | 18.54 | 50 | 7.228 | 7.246 |
| 10 | 103.19 | 17.65 | 50 | 7.228 | 7.232 |
| 11 | 103.29 | 18.31 | 50 | 7.227 | 7.247 |
| 12 | 103.09 | 17.04 | 50 | 7.225 | 7.24 |
| 13 | 103.02 | 16.66 | 50 | 7.223 | 7.244 |
| 14 | 102.99 | 16.47 | 50 | 7.223 | 7.242 |
| 15 | 103.12 | 17.24 | 50 | 7.223 | 7.239 |
| 16 | 102.89 | 15.94 | 50 | 7.222 | 7.231 |

Throughput total : gen=267.34 t/s, prefill=3036.02 t/s
VRAM total : 189518 MiB
VRAM détail : GPU0=1493, GPU1=44145, GPU2=8731, GPU3=38777, GPU4=41479, GPU5=6663, GPU6=41537, GPU7=6693

**Run 2**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 103.0 | 17.22 | 50 | 7.249 | 7.259 |
| 2 | 103.13 | 18.05 | 50 | 7.248 | 7.266 |
| 3 | 1504.05 | 8.07 | 50 | 7.121 | 7.126 |
| 4 | 103.23 | 18.74 | 50 | 7.246 | 7.26 |
| 5 | 103.17 | 18.27 | 50 | 7.244 | 7.251 |
| 6 | 103.1 | 17.84 | 50 | 7.243 | 7.257 |
| 7 | 103.2 | 18.5 | 50 | 7.243 | 7.251 |
| 8 | 103.03 | 17.42 | 50 | 7.243 | 7.263 |
| 9 | 103.07 | 17.63 | 50 | 7.239 | 7.245 |
| 10 | 102.97 | 17.02 | 50 | 7.239 | 7.252 |
| 11 | 102.87 | 16.46 | 50 | 7.237 | 7.253 |
| 12 | 102.94 | 16.83 | 50 | 7.237 | 7.254 |
| 13 | 102.9 | 16.64 | 50 | 7.238 | 7.257 |
| 14 | 102.77 | 15.93 | 50 | 7.237 | 7.253 |
| 15 | 102.84 | 16.27 | 50 | 7.235 | 7.244 |
| 16 | 102.8 | 16.1 | 50 | 7.235 | 7.241 |

Throughput total : gen=266.99 t/s, prefill=3049.07 t/s
VRAM total : 189518 MiB
VRAM détail : GPU0=1493, GPU1=44145, GPU2=8731, GPU3=38777, GPU4=41479, GPU5=6663, GPU6=41537, GPU7=6693

**Run 3**

| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1506.33 | 8.08 | 50 | 7.119 | 7.123 |
| 2 | 103.34 | 18.26 | 50 | 7.245 | 7.264 |
| 3 | 103.16 | 16.62 | 50 | 7.243 | 7.264 |
| 4 | 103.27 | 17.6 | 50 | 7.242 | 7.25 |
| 5 | 103.25 | 17.4 | 50 | 7.241 | 7.258 |
| 6 | 103.3 | 17.81 | 50 | 7.241 | 7.254 |
| 7 | 103.11 | 16.25 | 50 | 7.24 | 7.25 |
| 8 | 103.23 | 17.19 | 50 | 7.238 | 7.26 |
| 9 | 103.18 | 16.8 | 50 | 7.237 | 7.247 |
| 10 | 103.39 | 18.73 | 50 | 7.238 | 7.25 |
| 11 | 103.37 | 18.49 | 50 | 7.234 | 7.241 |
| 12 | 103.08 | 16.07 | 50 | 7.235 | 7.239 |
| 13 | 103.2 | 17.0 | 50 | 7.234 | 7.246 |
| 14 | 103.04 | 15.9 | 50 | 7.23 | 7.252 |
| 15 | 103.32 | 18.03 | 50 | 7.23 | 7.25 |
| 16 | 103.13 | 16.43 | 50 | 7.23 | 7.237 |

Throughput total : gen=266.66 t/s, prefill=3054.7 t/s
VRAM total : 189518 MiB
VRAM détail : GPU0=1493, GPU1=44145, GPU2=8731, GPU3=38777, GPU4=41479, GPU5=6663, GPU6=41537, GPU7=6693

---

## Fichiers de données

- `/root/small_ollama/H100/phase6_spread_results/8gpu/baseline_prefill.json`
- `/root/small_ollama/H100/phase6_spread_results/8gpu/baseline_generation.json`
- `/root/small_ollama/H100/phase6_spread_results/8gpu/concurrence.json`