# Phase 4 — Multi-session / Concurrence (1 GPU)

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2)
**GPU** : 1× NVIDIA L40S (GPU 0, 45 Go VRAM)
**Config** : défaut Ollama, num_ctx=32768
**Méthode** : Prompt ~500 tokens entrée, 50 tokens sortie. OLLAMA_NUM_PARALLEL ajusté à chaque niveau. 3 runs par niveau, médiane reportée.
**Baseline Phase 2** : prefill=2 948 t/s, gen=84.24 t/s

---

## Résumé par niveau de concurrence

| Sessions | Prefill/sess (t/s) | Gen/sess (t/s) | Throughput gen total (t/s) | Throughput prefill total (t/s) | Dégradation gen | VRAM pic (MiB) | Wall time (s) |
|---|---|---|---|---|---|---|---|
| 1 | 2 973 | 84.6 | 84.6 | 2 973 | — | 20 155 | 0.836 |
| 2 | 2 745 | 43.3 | 86.6 | 5 490 | -48.6% | 21 839 | 1.518 |
| 4 | 1 410 | 31.5 | 126.1 | 5 640 | -62.6% | 28 345 | 2.199 |
| **8** | **OOM** | **OOM** | **—** | **—** | **—** | **>45 Go** | **CRASH** |

---

## Détail par session (run médian)

### 1 session

| Session | Prefill (t/s) | Gen (t/s) | Tokens | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2 981 | 84.56 | 50 | 0.831 | 0.836 |

### 2 sessions simultanées

| Session | Prefill (t/s) | Gen (t/s) | Tokens | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 2 955 | 41.13 | 50 | 1.488 | 1.494 |
| 2 | 2 536 | 45.46 | 50 | 1.513 | 1.518 |

### 4 sessions simultanées

| Session | Prefill (t/s) | Gen (t/s) | Tokens | Total (s) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 1 485 | 29.61 | 50 | 2.145 | 2.153 |
| 2 | 1 335 | 33.38 | 50 | 2.194 | 2.199 |
| 3 | 1 339 | 33.87 | 50 | 2.193 | 2.197 |
| 4 | 1 481 | 29.21 | 50 | 2.143 | 2.148 |

### 8 sessions simultanées

**OOM** — `cudaMalloc failed: out of memory` (tentative d'allouer 34 Go pour le KV cache de 8 sessions × num_ctx=32768). Le modèle (19 Go) + 8 contextes ne tiennent pas dans 45 Go de VRAM.

---

## Observations

1. **Throughput total en génération** : augmente avec la concurrence (84 → 87 → 126 t/s), le GPU est mieux utilisé.
2. **Throughput total en prefill** : quasi identique entre 2 et 4 sessions (~5 500 t/s), suggérant une saturation de la bande passante.
3. **Dégradation par session** : la génération par session chute fortement (-49% à 2 sessions, -63% à 4 sessions). Le GPU partage ses ressources.
4. **Asymétrie entre sessions** : à 2 et 4 sessions, les sessions ne sont pas égales (Session 1 vs Session 2 ont des performances différentes). Possiblement lié à l'ordonnancement interne d'Ollama.
5. **VRAM** : croît avec le nombre de sessions parallèles (20.2 → 21.8 → 28.3 Go) à cause des KV caches multiples.
6. **8 sessions = OOM** sur 1 GPU avec num_ctx=32768. Il faudrait soit réduire num_ctx, soit utiliser plusieurs GPU (Phase 6).

## Point de rupture concurrence (1 GPU)

- **Maximum fonctionnel** : **4 sessions simultanées** (28.3 Go / 45 Go VRAM)
- **OOM** : 8 sessions avec num_ctx=32768
- **Sweet spot** : 2-4 sessions offrent le meilleur throughput total tout en restant stable

---

## Fichiers de données

- `/root/benchmark-granite/phase4_results/phase4_all_results.json`
