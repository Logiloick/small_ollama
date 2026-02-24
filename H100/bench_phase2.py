#!/usr/bin/env python3
"""
Phase 2 — Benchmark baseline Granite 4.0 Small-H
Test 1: Montée en puissance du prefill (taille prompt entrée croissante)
Test 2: Montée en puissance de la génération (taille sortie croissante)
3 runs par point, médiane reportée.
"""

import json
import requests
import time
import subprocess
import os
import statistics

MODEL = "granite4:small-h"
API = "http://localhost:11434/api/generate"
NUM_CTX = 32768  # contexte large pour ne pas bloquer les gros prompts
RUNS = 3
OUTDIR = "/root/small_ollama/H100/phase2_results"
os.makedirs(OUTDIR, exist_ok=True)

# ============================================================
# Génération de prompts de taille variable
# ============================================================

# Texte de remplissage (~200 tokens par bloc, contenu technique réaliste)
FILLER_BLOCK = """The modern computing landscape has evolved significantly over the past decades.
Processors have moved from single-core designs to multi-core architectures, enabling parallel
processing of tasks. Memory hierarchies include L1, L2, and L3 caches that help bridge the speed
gap between the CPU and main memory. Graphics processing units have become essential not only for
rendering but also for general-purpose computing tasks such as machine learning and scientific
simulations. Network protocols continue to evolve with new standards for higher bandwidth and
lower latency. Storage technologies have shifted from spinning disks to solid-state drives and
now to NVMe devices that connect directly to the PCIe bus for maximum throughput. Operating systems
manage these resources through sophisticated scheduling algorithms and memory management techniques.
Virtualization technologies allow multiple operating systems to run on a single physical machine,
improving resource utilization and enabling cloud computing at scale. Container technologies provide
lightweight isolation for applications. """

def make_prompt(target_tokens):
    """Génère un prompt d'environ target_tokens tokens (approximation: 1 token ~ 4 chars)"""
    target_chars = target_tokens * 4
    base = "Based on the following technical documentation, provide a brief summary:\n\n"
    filler = FILLER_BLOCK
    text = base
    while len(text) < target_chars:
        text += filler
    text = text[:target_chars]
    return text

def get_vram():
    """Récupère la VRAM utilisée par GPU"""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return result.stdout.strip()

def run_request(prompt, num_predict=-1, num_ctx=NUM_CTX):
    """Lance une requête Ollama et retourne les métriques"""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": num_ctx,
        }
    }
    if num_predict > 0:
        payload["options"]["num_predict"] = num_predict

    try:
        resp = requests.post(API, json=payload, timeout=600)
        data = resp.json()
    except Exception as e:
        return {"error": str(e)}

    # Extraire les métriques (durées en nanosecondes)
    prompt_eval_count = data.get("prompt_eval_count", 0)
    prompt_eval_duration = data.get("prompt_eval_duration", 0)
    eval_count = data.get("eval_count", 0)
    eval_duration = data.get("eval_duration", 0)
    total_duration = data.get("total_duration", 0)
    load_duration = data.get("load_duration", 0)

    prefill_tps = (prompt_eval_count / (prompt_eval_duration / 1e9)) if prompt_eval_duration > 0 else 0
    gen_tps = (eval_count / (eval_duration / 1e9)) if eval_duration > 0 else 0
    ttft_s = (load_duration + prompt_eval_duration) / 1e9
    total_s = total_duration / 1e9

    return {
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration_ns": prompt_eval_duration,
        "eval_count": eval_count,
        "eval_duration_ns": eval_duration,
        "total_duration_ns": total_duration,
        "load_duration_ns": load_duration,
        "prefill_tps": round(prefill_tps, 2),
        "gen_tps": round(gen_tps, 2),
        "ttft_s": round(ttft_s, 3),
        "total_s": round(total_s, 3),
    }

def warmup():
    """Charger le modèle en VRAM"""
    print("=== WARMUP — Chargement du modèle en VRAM ===")
    run_request("Hello, respond with OK.", num_predict=5)
    print(f"VRAM après warmup:\n{get_vram()}")
    print()

def median_metrics(results_list):
    """Calcule la médiane pour chaque métrique"""
    keys = ["prompt_eval_count", "eval_count", "prefill_tps", "gen_tps", "ttft_s", "total_s"]
    med = {}
    for k in keys:
        values = [r[k] for r in results_list if k in r and r[k] is not None]
        if values:
            med[k] = round(statistics.median(values), 2)
        else:
            med[k] = "N/A"
    return med

# ============================================================
# TEST 1: Montée en puissance PREFILL
# ============================================================
def test_prefill():
    print("=" * 70)
    print("TEST 1: MONTÉE EN PUISSANCE PREFILL")
    print("Sortie fixée à ~50 tokens, prompt d'entrée croissant")
    print("=" * 70)

    input_sizes = [100, 500, 1000, 2000, 4000, 8000, 16000]
    all_results = []

    for size in input_sizes:
        prompt = make_prompt(size)
        print(f"\n--- Prompt ~{size} tokens (num_predict=50, {RUNS} runs) ---")
        runs = []
        for run in range(1, RUNS + 1):
            print(f"  Run {run}/{RUNS}...", end=" ", flush=True)
            r = run_request(prompt, num_predict=50)
            if "error" in r:
                print(f"ERREUR: {r['error']}")
                runs.append(r)
            else:
                print(f"prefill={r['prefill_tps']} t/s ({r['prompt_eval_count']} tokens), "
                      f"gen={r['gen_tps']} t/s ({r['eval_count']} tokens), "
                      f"total={r['total_s']}s")
                runs.append(r)

        valid_runs = [r for r in runs if "error" not in r]
        if valid_runs:
            med = median_metrics(valid_runs)
            med["target_input_tokens"] = size
            all_results.append(med)
            print(f"  MÉDIANE: prefill={med['prefill_tps']} t/s, gen={med['gen_tps']} t/s, "
                  f"prompt_tokens={med['prompt_eval_count']}, total={med['total_s']}s")
        else:
            print(f"  TOUTES LES RUNS ONT ÉCHOUÉ — point de saturation probable")
            all_results.append({"target_input_tokens": size, "error": "all runs failed"})
            break

    # Sauver les résultats
    with open(f"{OUTDIR}/test1_prefill.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n\n=== RÉSUMÉ TEST PREFILL ===")
    print(f"{'Input tokens':>14} | {'Prefill t/s':>12} | {'Gen t/s':>10} | {'TTFT (s)':>10} | {'Total (s)':>10}")
    print("-" * 70)
    for r in all_results:
        if "error" in r:
            print(f"{r['target_input_tokens']:>14} | {'ERREUR':>12} |")
        else:
            print(f"{r['target_input_tokens']:>14} | {r['prefill_tps']:>12} | {r['gen_tps']:>10} | {r['ttft_s']:>10} | {r['total_s']:>10}")
    print()
    return all_results

# ============================================================
# TEST 2: Montée en puissance GÉNÉRATION
# ============================================================
def test_generation():
    print("=" * 70)
    print("TEST 2: MONTÉE EN PUISSANCE GÉNÉRATION")
    print("Prompt d'entrée court (~100 tokens), sortie croissante")
    print("=" * 70)

    prompt = "Explain in great detail how modern computer processors work, covering architecture, pipelining, caching, branch prediction, and multi-core design."
    output_sizes = [50, 200, 500, 1000, 2000, 4000]
    all_results = []

    for size in output_sizes:
        print(f"\n--- num_predict={size} ({RUNS} runs) ---")
        runs = []
        for run in range(1, RUNS + 1):
            print(f"  Run {run}/{RUNS}...", end=" ", flush=True)
            r = run_request(prompt, num_predict=size)
            if "error" in r:
                print(f"ERREUR: {r['error']}")
                runs.append(r)
            else:
                print(f"prefill={r['prefill_tps']} t/s, "
                      f"gen={r['gen_tps']} t/s ({r['eval_count']} tokens), "
                      f"total={r['total_s']}s")
                runs.append(r)

        valid_runs = [r for r in runs if "error" not in r]
        if valid_runs:
            med = median_metrics(valid_runs)
            med["target_output_tokens"] = size
            all_results.append(med)
            print(f"  MÉDIANE: gen={med['gen_tps']} t/s, "
                  f"eval_count={med['eval_count']}, total={med['total_s']}s")
        else:
            print(f"  TOUTES LES RUNS ONT ÉCHOUÉ — point de saturation probable")
            all_results.append({"target_output_tokens": size, "error": "all runs failed"})
            break

    # Sauver les résultats
    with open(f"{OUTDIR}/test2_generation.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n\n=== RÉSUMÉ TEST GÉNÉRATION ===")
    print(f"{'Target tokens':>14} | {'Actual tokens':>14} | {'Gen t/s':>10} | {'Prefill t/s':>12} | {'Total (s)':>10}")
    print("-" * 75)
    for r in all_results:
        if "error" in r:
            print(f"{r['target_output_tokens']:>14} | {'ERREUR':>14} |")
        else:
            print(f"{r['target_output_tokens']:>14} | {r['eval_count']:>14} | {r['gen_tps']:>10} | {r['prefill_tps']:>12} | {r['total_s']:>10}")
    print()
    return all_results

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    warmup()

    print(f"\nVRAM avant tests:\n{get_vram()}\n")

    prefill_results = test_prefill()
    gen_results = test_generation()

    print(f"\nVRAM après tous les tests:\n{get_vram()}\n")
    print(f"Résultats sauvés dans {OUTDIR}/")
