# Phase 3 — Optimisation configuration Ollama

**Date** : 2026-02-23
**Modèle** : granite4:small-h (19 Go, 32B-a9b, hybride Mamba-2)
**GPU** : 1× NVIDIA L40S (GPU 0)
**Méthode** : Prompt ~500 tokens d'entrée, 50 tokens de sortie, 3 runs par point, médiane reportée. Un seul paramètre modifié à la fois.
**Baseline** : prefill=2 948 t/s, gen=84.24 t/s, total=0.84s, VRAM=20.2 Go

---

## Test 1 : num_ctx (taille du contexte)

| num_ctx | Prefill (t/s) | Gen (t/s) | Total (s) | VRAM (MiB) |
|---|---|---|---|---|
| 2 048 | 2 967 | 84.43 | 0.84 | 19 671 |
| 4 096 | 2 949 | 84.56 | 0.84 | 19 583 |
| 8 192 | 2 948 | 84.13 | 0.84 | 19 647 |
| 16 384 | 2 929 | 84.26 | 0.84 | 19 899 |
| **32 768** | **2 956** | **84.21** | **0.84** | **20 155** |

**Conclusion** : Aucun impact significatif sur les performances. La VRAM varie peu (~500 MiB entre 2K et 32K). Autant garder un grand contexte.

---

## Test 2 : num_batch (taille du batch de prefill)

| num_batch | Prefill (t/s) | Gen (t/s) | Total (s) | VRAM (MiB) |
|---|---|---|---|---|
| 128 | **1 781** | 84.43 | 0.93 | 19 897 |
| 256 | **2 246** | 84.42 | 0.88 | 19 983 |
| **512** | **2 954** | **84.27** | **0.84** | **20 155** |
| 1024 | 2 955 | 84.55 | 0.83 | 20 501 |

**Conclusion** : Impact majeur sur le prefill. En dessous de 512, le prefill est dégradé (-40% à 128). Au-dessus de 512, plus de gain. **512 (défaut) est optimal.**

---

## Test 3 : num_gpu (layers sur GPU vs CPU)

| Config | Prefill (t/s) | Gen (t/s) | Total (s) | VRAM (MiB) |
|---|---|---|---|---|
| num_gpu=0 (CPU only) | 38.5 | 3.27 | 25.22 | 0 |
| num_gpu=32 (~50%) | 508 | **1.90** | 27.24 | 16 229 |
| **num_gpu=999 (100% GPU)** | **2 962** | **84.59** | **0.84** | **20 155** |

**Conclusion** : Le tout-GPU est indispensable. Le CPU only est 25× plus lent en génération. Le split 50/50 est le **pire** cas : la génération tombe à 1.9 t/s (pire que CPU only !) à cause du va-et-vient CPU↔GPU. **100% GPU obligatoire.**

---

## Test 4 : use_mmap

| use_mmap | Prefill (t/s) | Gen (t/s) | Total (s) |
|---|---|---|---|
| true | 2 952 | 84.78 | 0.84 |
| false | 2 965 | 84.20 | 0.84 |

**Conclusion** : Aucune différence. Le modèle est entièrement en VRAM, mmap n'a pas d'impact.

---

## Test 5 : num_thread (threads CPU)

| num_thread | Prefill (t/s) | Gen (t/s) | Total (s) |
|---|---|---|---|
| auto | 2 971 | 84.72 | 0.83 |
| 32 (N/2) | 2 972 | 84.65 | 0.83 |
| 64 (N) | 2 971 | 84.74 | 0.83 |

**Conclusion** : Aucune différence. L'inférence est GPU-bound, les threads CPU n'ont pas d'impact.

---

## Test 6 : Impact num_ctx sur génération longue (num_predict=500)

| num_ctx | Prefill (t/s) | Gen (t/s) | Total (s) | VRAM (MiB) |
|---|---|---|---|---|
| 4 096 | 2 966 | 83.35 | 2.92 | 19 583 |
| 8 192 | 2 951 | 82.94 | 2.53 | 19 647 |
| 32 768 | 2 970 | 83.06 | 3.40 | 20 155 |

**Conclusion** : Pas d'impact significatif sur la vitesse de génération.

---

## Test 7 : KV cache quantization + Flash Attention

Paramètre `OLLAMA_KV_CACHE_TYPE` (f16, q8_0, q4_0) et `OLLAMA_FLASH_ATTENTION` (0, 1).
Nécessite un redémarrage d'Ollama à chaque changement. Testé avec prompt moyen (~500 tokens) et grand prompt (~8000 tokens).

### Prompt moyen (~500 tokens entrée, 50 tokens sortie)

| Config | Prefill (t/s) | Gen (t/s) | VRAM (MiB) |
|---|---|---|---|
| **f16 (défaut)** | **2 975** | **84.72** | **20 155** |
| q8_0 | 2 967 | 84.65 | 20 155 |
| q4_0 | 2 971 | 84.17 | 20 155 |
| f16 + Flash Attention | 2 948 | 84.48 | 20 155 |
| q8_0 + Flash Attention | 2 942 | 84.33 | 20 043 |
| q4_0 + Flash Attention | 2 964 | 84.61 | **19 915** |

### Grand prompt (~8000 tokens entrée, 50 tokens sortie)

| Config | Prefill (t/s) | Gen (t/s) | VRAM (MiB) |
|---|---|---|---|
| **f16 (défaut)** | **3 138** | **83.73** | **20 159** |
| q8_0 | 3 137 | 83.58 | 20 157 |
| q4_0 | 3 134 | 83.39 | 20 159 |
| f16 + Flash Attention | 3 135 | 83.60 | 20 157 |
| q8_0 + Flash Attention | 3 133 | 83.57 | 20 045 |
| q4_0 + Flash Attention | 3 137 | 83.68 | **19 917** |

**Conclusion** : Aucun impact significatif sur les performances (variations < 0.5%). Le q4_0 + Flash Attention économise ~240 MiB de VRAM, un gain qui sera plus visible lors du stress test contexte (Phase 5) avec des num_ctx extrêmes.

---

## Configuration optimale identifiée

| Paramètre | Valeur optimale | Justification |
|---|---|---|
| num_ctx | 32 768 (défaut) | Pas d'impact perf, maximise le contexte disponible |
| num_batch | 512 (défaut) | Plateau de prefill atteint, pas de gain à 1024 |
| num_gpu | 999 (toutes les layers) | 100% GPU obligatoire, le split est catastrophique |
| use_mmap | true (défaut) | Pas d'impact |
| num_thread | auto (défaut) | Pas d'impact, GPU-bound |
| KV cache | f16 (défaut) | Pas d'impact perf ; q4_0+FA économise ~240 MiB (utile pour gros contextes) |
| Flash Attention | off (défaut) | Pas d'impact perf à ces tailles de contexte |

**Résultat : la configuration par défaut d'Ollama est déjà optimale pour ce modèle sur 1 GPU L40S.** Le KV cache quantisé (q4_0) + Flash Attention sera utile en Phase 5 pour repousser les limites de contexte.

---

## Fichiers de données

- `/root/benchmark-granite/phase3_results/phase3_all_results.json`
- `/root/benchmark-granite/phase3_results/phase3_kvcache.json`
