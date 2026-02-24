# Fiche d'identité serveur — Phase 1

**Date** : 2026-02-23
**Benchmark** : Ollama — Granite 4.0 Small-H (IBM) — Serveur unique (8 GPU)

---

## CPU

| Élément | Valeur |
|---|---|
| Architecture | x86_64 |
| Processeur | AMD EPYC 7413 24-Core |
| Sockets | 2 |
| Cores par socket | 32 |
| Threads par core | 1 (pas d'hyperthreading) |
| **Total cores** | **64** |
| Cache L1d / L1i | 4 MiB / 4 MiB |
| Cache L2 | 32 MiB |
| Cache L3 | 1 GiB |
| NUMA nodes | 2 (0-31 / 32-63) |

## RAM

| Élément | Valeur |
|---|---|
| RAM totale | **755 Gi** (48 × 16 Go, ECC) |
| Type | DDR4-3200 (CPU hôte : EPYC 7413 Milan) |
| Swap | **0 B (aucun swap)** |
| Environnement | VM QEMU |
| Bande passante lecture (1 thread) | 16.4 Go/s |
| Bande passante lecture (64 threads) | 85.5 Go/s |
| Bande passante écriture (1 thread) | 11.1 Go/s |
| Bande passante écriture (64 threads) | 106.6 Go/s |
| Théorique max (CPU hôte) | ~409 Go/s (DDR4-3200, 2×8 canaux) |

## GPU (×8)

| Élément | Valeur |
|---|---|
| Modèle | **NVIDIA L40S** |
| Nombre | **8** |
| Architecture | Ada Lovelace (AD102) |
| VRAM par GPU | **46 068 MiB (~45 Go)** |
| VRAM totale (8 GPU) | **~360 Go** |
| Type VRAM | GDDR6 ECC |
| Bus mémoire | 384-bit |
| **Bande passante mémoire** | **864 Go/s par GPU** |
| CUDA Cores | 18 176 |
| Tensor Cores | 568 (4ème gen) |
| Clock max GPU | 2520 MHz |
| Clock max mémoire | 9001 MHz |
| PCIe | Gen 4 x16 (Gen 1 en idle) |
| Interconnexion inter-GPU | PHB (pas de NVLink) |
| TDP | 350W |
| Température idle | 25-28°C |

## Stockage

| Élément | Valeur |
|---|---|
| Disque système | sda — 116.4 Go (virtuel) |
| Disque scratch | sdb — 11.6 To (virtuel) |
| NVMe | Aucun |

## Software

| Élément | Valeur |
|---|---|
| OS | Ubuntu 24.04.3 LTS (Noble Numbat) |
| Kernel | 6.8.0-88-generic |
| Driver NVIDIA | 580.95.05 |
| CUDA | 13.0 |
| nvcc | Non installé |
| Ollama | **0.16.3** |
| Modèle | **granite4:small-h** (19 Go, 32B-a9b, hybride Mamba-2) |

## Topologie GPU (nvidia-smi topo -m)

```
        GPU0  GPU1  GPU2  GPU3  GPU4  GPU5  GPU6  GPU7
GPU0     X    PHB   PHB   PHB   PHB   PHB   PHB   PHB
GPU1    PHB    X    PHB   PHB   PHB   PHB   PHB   PHB
GPU2    PHB   PHB    X    PHB   PHB   PHB   PHB   PHB
GPU3    PHB   PHB   PHB    X    PHB   PHB   PHB   PHB
GPU4    PHB   PHB   PHB   PHB    X    PHB   PHB   PHB
GPU5    PHB   PHB   PHB   PHB   PHB    X    PHB   PHB
GPU6    PHB   PHB   PHB   PHB   PHB   PHB    X    PHB
GPU7    PHB   PHB   PHB   PHB   PHB   PHB   PHB    X
```

PHB = PCIe Host Bridge (communication via CPU). Pas de NVLink.

## Points d'attention

1. **Pas de swap** — OOM killer direct en cas de saturation mémoire
2. **Pas de NVLink** — scaling multi-GPU limité par la bande passante PCIe
3. **VM QEMU** — bande passante mémoire mesurée ~4x inférieure au théorique du CPU hôte
4. **PCIe Gen 1 en idle** — passera en Gen 4 sous charge (à vérifier pendant les tests)
