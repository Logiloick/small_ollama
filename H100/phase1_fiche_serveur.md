# Fiche d'identité serveur — Phase 1

**Date** : 2026-02-24
**Benchmark** : Ollama — Granite 4.0 Small-H (IBM) — Serveur unique (8 GPU)

---

## CPU

| Élément | Valeur |
|---|---|
| Architecture | x86_64 |
| Processeur | Intel Xeon Platinum 8452Y |
| Sockets | 2 |
| Cores par socket | 64 |
| Threads par core | 1 (pas d'hyperthreading) |
| **Total cores** | **128** |
| Cache L1d / L1i | 4 MiB / 4 MiB |
| Cache L2 | 512 MiB |
| Cache L3 | 32 MiB |
| NUMA nodes | 2 (0-63 / 64-127) |

## RAM

| Élément | Valeur |
|---|---|
| RAM totale | **944 Gi** (~990 Go physique) |
| Swap | **0 B (aucun swap)** |
| Environnement | VM QEMU (KVM) |

## GPU (×8)

| Élément | Valeur |
|---|---|
| Modèle | **NVIDIA H100 80GB HBM3** |
| Nombre | **8** |
| Architecture | Hopper (GH100) |
| VRAM par GPU | **81 559 MiB (~80 Go)** |
| VRAM totale (8 GPU) | **~640 Go** |
| Type VRAM | HBM3 ECC |
| Bus mémoire | 5120-bit |
| **Bande passante mémoire** | **~3 350 Go/s par GPU** |
| CUDA Cores | 14 592 |
| Tensor Cores | 456 (4ème gen) |
| Clock max GPU | 1980 MHz |
| Clock max mémoire | 2619 MHz |
| PCIe | Gen 5 x16 |
| **Interconnexion inter-GPU** | **NVLink NV18 (full mesh)** |
| TDP | 700W |
| Température idle | 27-34°C |

## Stockage

| Élément | Valeur |
|---|---|
| Disque système | sda — 116.4 Go (virtuel) |
| Disque scratch | sdb — 11.6 To (monté sur /scratch) |
| NVMe | Aucun |

## Software

| Élément | Valeur |
|---|---|
| OS | Ubuntu 24.04.3 LTS (Noble Numbat) |
| Kernel | 6.8.0-88-generic |
| Driver NVIDIA | 580.95.05 |
| CUDA | 13.0 |
| nvcc | Non installé |
| Ollama | **0.17.0** |
| Modèle | **granite4:small-h** (19 Go, 32B-a9b, hybride Mamba-2) |

## Topologie GPU (nvidia-smi topo -m)

```
        GPU0  GPU1  GPU2  GPU3  GPU4  GPU5  GPU6  GPU7
GPU0     X    NV18  NV18  NV18  NV18  NV18  NV18  NV18
GPU1    NV18   X    NV18  NV18  NV18  NV18  NV18  NV18
GPU2    NV18  NV18   X    NV18  NV18  NV18  NV18  NV18
GPU3    NV18  NV18  NV18   X    NV18  NV18  NV18  NV18
GPU4    NV18  NV18  NV18  NV18   X    NV18  NV18  NV18
GPU5    NV18  NV18  NV18  NV18  NV18   X    NV18  NV18
GPU6    NV18  NV18  NV18  NV18  NV18  NV18   X    NV18
GPU7    NV18  NV18  NV18  NV18  NV18  NV18  NV18   X
```

NV18 = Full mesh NVLink (18 liens par GPU). Bande passante bidirectionnelle ~900 Go/s par GPU.

## Comparaison avec le serveur L40S

| Caractéristique | L40S | H100 | Ratio |
|---|---|---|---|
| GPU | 8× NVIDIA L40S | 8× NVIDIA H100 80GB HBM3 | — |
| VRAM/GPU | 45 Go GDDR6 | 80 Go HBM3 | 1.8× |
| Bande passante mém. | 864 Go/s | ~3 350 Go/s | 3.9× |
| Interconnexion | PCIe PHB | NVLink NV18 full mesh | >>10× |
| PCIe | Gen 4 x16 | Gen 5 x16 | 2× |
| CPU | 2× AMD EPYC 7413 (64c) | 2× Intel Xeon 8452Y (128c) | 2× cores |
| RAM | 755 Gi | 944 Gi | 1.25× |
| TDP/GPU | 350W | 700W | 2× |

## Points d'attention

1. **Pas de swap** — OOM killer direct en cas de saturation mémoire
2. **NVLink NV18 full mesh** — scaling multi-GPU attendu excellent (contrairement au L40S limité par PCIe PHB)
3. **VM QEMU** — bande passante mémoire CPU potentiellement inférieure au théorique
4. **PCIe Gen 5 actif** — même en idle (contrairement au L40S qui tombait en Gen 1)
5. **HBM3 ~3.9× plus rapide que GDDR6** — gains majeurs attendus sur le prefill (memory-bound)
