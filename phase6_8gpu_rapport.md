# Phase 6 — 8 GPU (CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7)

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2)
**GPU** : 8× NVIDIA L40S (360 Go VRAM totale)
**Config** : défaut Ollama, num_ctx=32768

---

## Baseline mono-session (8 GPU)

| Input tokens | Prefill (t/s) | Gen (t/s) | Ratio vs 1 GPU |
|---|---|---|---|
| 106 | 1 597 | 84.88 | 1.00× |
| 377 | 2 952 | 84.68 | 1.00× |
| 720 | 2 931 | 84.62 | 1.00× |
| 1 406 | 3 114 | 84.57 | 1.00× |
| 2 773 | 3 101 | 84.13 | 1.00× |
| 5 508 | 3 138 | 83.82 | 1.00× |
| 10 986 | 3 121 | 82.74 | 1.00× |

**Conclusion** : Aucun gain mono-session. Identique à 1 GPU. Le modèle (20.2 Go) reste entièrement sur GPU 0.

---

## Concurrence (8 GPU)

### Résumé

| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM totale (MiB) | Wall (s) |
|---|---|---|---|---|---|
| 1 | 84.5 | 84.5 | — | 20 178 | 0.830 |
| 2 | 44.2 | 88.5 | -47.6% | 21 862 | 1.514 |
| 4 | 32.1 | 128.4 | -62.0% | 28 366 | 2.198 |
| 8 | 22.5 | 179.7 | -73.4% | 60 690 | 3.294 |
| **16** | **OOM** | **—** | **—** | **>360 Go** | **CRASH** |

### Détail — 8 sessions

| Session | Prefill (t/s) | Gen (t/s) | Total (s) | Wall (s) |
|---|---|---|---|---|
| 1 | 1 506 | 18.96 | 3.208 | 3.214 |
| 2 | 556 | 23.53 | 3.286 | 3.290 |
| 3 | 557 | 23.78 | 3.280 | 3.291 |
| 4 | 555 | 23.30 | 3.280 | 3.287 |
| 5 | 554 | 23.06 | 3.276 | 3.289 |
| 6 | 557 | 24.02 | 3.276 | 3.286 |
| 7 | 1 503 | 18.80 | 3.197 | 3.203 |
| 8 | 558 | 24.28 | 3.276 | 3.286 |

### 16 sessions — OOM

Tentative d'allouer 137 Go sur CUDA1. Le KV cache de 16 sessions × num_ctx=32768 dépasse la VRAM disponible.

---

## Comparaison complète 1 vs 2 vs 4 vs 8 GPU

### Mono-session (prefill ~500 tokens)

| GPU | Prefill (t/s) | Gen (t/s) | VRAM (MiB) |
|---|---|---|---|
| 1 | 2 952 | 84.19 | 20 155 |
| 2 | 2 954 | 84.32 | 20 158 |
| 4 | 2 971 | 84.37 | 20 164 |
| 8 | 2 952 | 84.68 | 20 178 |

**Aucun scaling mono-session.** Le modèle reste sur 1 GPU.

### 8 sessions simultanées

| GPU | Gen/sess (t/s) | Throughput (t/s) | VRAM (MiB) | Statut |
|---|---|---|---|---|
| 1 | OOM | — | >45 000 | CRASH |
| 2 | 21.7 | 173.5 | 60 672 | OK |
| 4 | 23.0 | 184.2 | 60 678 | OK |
| 8 | 22.5 | 179.7 | 60 690 | OK |

### Par session — Gen (t/s) selon le nombre de GPU

| Sessions | 1 GPU | 2 GPU | 4 GPU | 8 GPU |
|---|---|---|---|---|
| 1 | 84.6 | 84.6 | 84.6 | 84.5 |
| 2 | 43.3 | 43.4 | 43.5 | 44.2 |
| 4 | 31.5 | 32.3 | 31.7 | 32.1 |
| 8 | OOM | 21.7 | 23.0 | 22.5 |

---

## Observations clés

1. **Aucun scaling mono-session** : le modèle de 19 Go tient sur 1 GPU (45 Go VRAM). Les GPU supplémentaires ne sont pas utilisés pour l'inférence mono-session.

2. **Le scaling multi-GPU est purement VRAM** : les GPU supplémentaires servent uniquement de réserve pour les KV caches des sessions parallèles. Pas d'accélération du calcul.

3. **Performances quasi identiques 2 vs 4 vs 8 GPU** : à 8 sessions, on obtient ~22 t/s/session et ~180 t/s de throughput total quel que soit le nombre de GPU (2, 4 ou 8). La VRAM totale utilisée est la même (~60 Go).

4. **Distribution VRAM surprenante** : même avec 8 GPU, Ollama concentre le KV cache sur GPU 0 et GPU 1 (~30 Go chacun). Les GPU 2-7 restent quasi vides. Ollama ne distribue pas le KV cache sur tous les GPU disponibles.

5. **16 sessions OOM même sur 8 GPU** : le KV cache de 16 sessions × 32K contexte nécessite ~137 Go, ce qui dépasse la capacité même avec 8 GPU (Ollama essaie d'allouer tout sur CUDA1).

6. **Le bottleneck est Ollama** : le framework ne distribue pas efficacement les ressources multi-GPU. Un framework comme vLLM ou TGI pourrait potentiellement mieux exploiter les 8 GPU.

---

## Fichiers de données

- `/root/benchmark-granite/phase6_8gpu_results/baseline_prefill.json`
- `/root/benchmark-granite/phase6_8gpu_results/baseline_generation.json`
- `/root/benchmark-granite/phase6_8gpu_results/concurrence_8gpu.json`
