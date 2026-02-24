# Phase 6 — Rapport comparatif : Multi-GPU avec OLLAMA_SCHED_SPREAD=true

**Date** : 2026-02-24 11:18:37
**Modèle** : granite4:small-h (19 Go)
**Serveur** : 8× NVIDIA L40S (45 Go VRAM chacune)
**Ollama** : v0.16.3 avec OLLAMA_SCHED_SPREAD=true

---

## 1. Mono-session — Comparaison toutes configs

### Prefill (~500 tokens input)

| Config | Prefill (t/s) | Scaling vs 1 GPU | Gen (t/s) | Scaling vs 1 GPU |
|---|---|---|---|---|
| 1 GPU (ref) | 2952 | 1.00× | 84.24 | 1.00× |
| 2 GPU sans spread | 2954 | 1.00× | 84.32 | 1.00× |
| 4 GPU sans spread | 2971 | 1.01× | 84.37 | 1.00× |
| 8 GPU sans spread | 2952 | 1.00× | 84.68 | 1.01× |
| **2 GPU spread** | **2402.01** | **0.81×** | **103.51** | **1.23×** |
| **4 GPU spread** | **1942.05** | **0.66×** | **93.89** | **1.11×** |
| **8 GPU spread** | **1510.35** | **0.51×** | **87.48** | **1.04×** |

### Distribution VRAM (après warmup)

| Config | Distribution VRAM |
|---|---|
| 1 GPU | 20 155 MiB sur GPU 0 |
| 2 GPU spread | GPU0=10687 MiB, GPU1=14085 MiB (total=24772 MiB) |
| 4 GPU spread | GPU0=6021 MiB, GPU1=8933 MiB, GPU2=9311 MiB, GPU3=9041 MiB (total=33306 MiB) |
| 8 GPU spread | GPU0=2857 MiB, GPU1=6815 MiB, GPU2=6773 MiB, GPU3=3887 MiB, GPU4=6647 MiB, GPU5=6313 MiB, GPU6=6705 MiB, GPU7=6419 MiB (total=46416 MiB) |

### Prefill ramp-up complet

| Input tokens | 1 GPU (ref) | 2 GPU spread | 4 GPU spread | 8 GPU spread |
|---|---|---|---|---|
| 100 | 1591 | 1399.53 | 1226.95 | 1029.34 |
| 500 | 2952 | 2402.01 | 1942.05 | 1510.35 |
| 1000 | 2934 | 2966.36 | 2133.6 | 1552.41 |
| 2000 | 3108 | 3333.79 | 2231.36 | 1602.34 |
| 4000 | 3098 | 3578.09 | 2276.9 | 1605.72 |
| 8000 | 3137 | 3642.42 | 2273.47 | 1602.89 |
| 16000 | 3120 | 3585.73 | 2222.96 | 1573.15 |

### Génération ramp-up complet

| Target tokens | 1 GPU (ref) | 2 GPU spread | 4 GPU spread | 8 GPU spread |
|---|---|---|---|---|
| 50 | 84.36 | 103.51 | 93.89 | 87.48 |
| 200 | 83.08 | 102.17 | 92.67 | 86.13 |
| 500 | 82.85 | 101.93 | 92.64 | 86.35 |
| 1000 | 82.82 | 101.81 | 93.93 | 87.62 |
| 2000 | 82.77 | 101.7 | 93.86 | 88.08 |
| 4000 | 82.79 | 101.72 | 93.92 | 88.14 |

---

## 2. Concurrence — Comparaison

### 1 session(s) simultanée(s)

| Config | Gen/sess (t/s) | Throughput total (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 GPU | 84.6 | 84.6 | 20155 | OK |
| **2 GPU spread** | **103.0** | **103.0** | **24776** | **OK** |
| **4 GPU spread** | **98.2** | **98.2** | **33306** | **OK** |
| **8 GPU spread** | **91.4** | **91.4** | **46464** | **OK** |

### 2 session(s) simultanée(s)

| Config | Gen/sess (t/s) | Throughput total (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 GPU | 43.3 | 86.6 | 21839 | OK |
| **2 GPU spread** | **47.8** | **95.6** | **26876** | **OK** |
| **4 GPU spread** | **44.4** | **88.8** | **35666** | **OK** |
| **8 GPU spread** | **42.0** | **83.9** | **48832** | **OK** |

### 4 session(s) simultanée(s)

| Config | Gen/sess (t/s) | Throughput total (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 GPU | 31.5 | 126.1 | 28345 | OK |
| **2 GPU spread** | **36.3** | **145.3** | **34156** | **OK** |
| **4 GPU spread** | **34.3** | **137.3** | **43466** | **OK** |
| **8 GPU spread** | **32.3** | **129.1** | **56666** | **OK** |

### 8 session(s) simultanée(s)

| Config | Gen/sess (t/s) | Throughput total (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 GPU | OOM | — | >45 000 | CRASH |
| 2 GPU sans spread | 21.7 | 173.5 | 60 672 | OK |
| 4 GPU sans spread | 23.0 | 184.2 | 60 678 | OK |
| 8 GPU sans spread | 22.5 | 179.7 | 60 690 | OK |
| **2 GPU spread** | **27.4** | **219.6** | **60988** | **OK** |
| **4 GPU spread** | **24.7** | **197.7** | **71338** | **OK** |
| **8 GPU spread** | **22.7** | **181.5** | **84554** | **OK** |

### 16 session(s) simultanée(s)

| Config | Gen/sess (t/s) | Throughput total (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 GPU | — | — | — | non testé |
| **2 GPU spread** | **18.1** | **289.5** | **155858** | **OK** |
| **4 GPU spread** | **17.8** | **284.9** | **176248** | **OK** |
| **8 GPU spread** | **16.7** | **267.0** | **189518** | **OK** |

---

## 3. Scaling factor (perf N GPU / perf 1 GPU)

### Mono-session

| Config | Prefill scaling | Gen scaling |
|---|---|---|
| 1 GPU | 1.00× | 1.00× |
| 2 GPU spread | 0.81× | 1.23× |
| 4 GPU spread | 0.66× | 1.11× |
| 8 GPU spread | 0.51× | 1.04× |

### Throughput total en concurrence (8 sessions)

| Config | Throughput (t/s) | Scaling vs 1 GPU mono |
|---|---|---|
| 1 GPU 1 sess | 84.24 | 1.00× |
| 2 GPU spread 8 sess | 219.6 | 2.61× |
| 4 GPU spread 8 sess | 197.7 | 2.35× |
| 8 GPU spread 8 sess | 181.5 | 2.15× |

---

## 4. Détail par session — Concurrence 8 sessions

Run médian pour chaque config GPU.

### 2 GPU spread — 8 sessions (run 3)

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

Throughput total : gen=219.58 t/s
VRAM total : 60988 MiB
VRAM détail : GPU0=29355, GPU1=31633, GPU2=0, GPU3=0, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 4 GPU spread — 8 sessions (run 1)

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

Throughput total : gen=197.69 t/s
VRAM total : 71322 MiB
VRAM détail : GPU0=16365, GPU1=18157, GPU2=18563, GPU3=18237, GPU4=0, GPU5=0, GPU6=0, GPU7=0

### 8 GPU spread — 8 sessions (run 3)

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

Throughput total : gen=181.54 t/s
VRAM total : 84554 MiB
VRAM détail : GPU0=1957, GPU1=17075, GPU2=7959, GPU3=12999, GPU4=15731, GPU5=6483, GPU6=15789, GPU7=6561

---

## 5. Conclusions

*(À compléter après analyse des résultats)*
