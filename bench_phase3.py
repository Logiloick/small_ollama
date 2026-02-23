#!/usr/bin/env python3
"""
Phase 3 — Optimisation configuration Ollama
Test de chaque paramètre un par un, comparaison à la baseline Phase 2.
Prompt de référence : ~500 tokens d'entrée, 50 tokens de sortie.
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
RUNS = 3
OUTDIR = "/root/benchmark-granite/phase3_results"
os.makedirs(OUTDIR, exist_ok=True)

# Prompt de référence ~500 tokens d'entrée (identique Phase 2)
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
    target_chars = target_tokens * 4
    base = "Based on the following technical documentation, provide a brief summary:\n\n"
    text = base
    while len(text) < target_chars:
        text += FILLER_BLOCK
    return text[:target_chars]

PROMPT = make_prompt(500)

def get_vram():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return result.stdout.strip()

def unload_model():
    """Décharger le modèle de la VRAM"""
    try:
        requests.post(API, json={"model": MODEL, "keep_alive": 0}, timeout=30)
        time.sleep(3)
    except:
        pass

def run_request(prompt, options):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": options
    }
    try:
        resp = requests.post(API, json=payload, timeout=600)
        data = resp.json()
    except Exception as e:
        return {"error": str(e)}

    if "error" in data:
        return {"error": data["error"]}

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
        "eval_count": eval_count,
        "prefill_tps": round(prefill_tps, 2),
        "gen_tps": round(gen_tps, 2),
        "ttft_s": round(ttft_s, 3),
        "total_s": round(total_s, 3),
        "load_duration_s": round(load_duration / 1e9, 3),
    }

def median_metrics(results_list):
    keys = ["prompt_eval_count", "eval_count", "prefill_tps", "gen_tps", "ttft_s", "total_s", "load_duration_s"]
    med = {}
    for k in keys:
        values = [r[k] for r in results_list if k in r]
        if values:
            med[k] = round(statistics.median(values), 2)
    return med

def run_test(label, options, num_predict=50):
    """Lance 3 runs avec les options données et retourne la médiane"""
    options["num_predict"] = num_predict
    print(f"\n  --- {label} ---")
    runs = []
    for run in range(1, RUNS + 1):
        print(f"    Run {run}/{RUNS}...", end=" ", flush=True)
        r = run_request(PROMPT, options)
        if "error" in r:
            print(f"ERREUR: {r['error']}")
            runs.append(r)
        else:
            print(f"prefill={r['prefill_tps']} t/s, gen={r['gen_tps']} t/s, "
                  f"total={r['total_s']}s, load={r['load_duration_s']}s")
            runs.append(r)

    valid = [r for r in runs if "error" not in r]
    if valid:
        med = median_metrics(valid)
        med["label"] = label
        vram = get_vram()
        med["vram"] = vram
        print(f"    MÉDIANE: prefill={med['prefill_tps']} t/s, gen={med['gen_tps']} t/s, total={med['total_s']}s")
        print(f"    VRAM: {vram}")
        return med
    else:
        print(f"    TOUTES LES RUNS ONT ÉCHOUÉ")
        return {"label": label, "error": "all runs failed"}

def warmup(options):
    """Warmup : charger le modèle avec les options données"""
    payload = {
        "model": MODEL,
        "prompt": "Hello",
        "stream": False,
        "options": options
    }
    payload["options"]["num_predict"] = 5
    try:
        requests.post(API, json=payload, timeout=300)
    except:
        pass
    time.sleep(1)

# ============================================================
# BASELINE DE RÉFÉRENCE (config par défaut, num_ctx=32768)
# ============================================================
print("=" * 70)
print("BASELINE DE RÉFÉRENCE")
print("=" * 70)

baseline_opts = {"num_ctx": 32768}
warmup(baseline_opts.copy())
baseline = run_test("baseline (num_ctx=32768, défaut)", baseline_opts.copy())

all_results = {"baseline": baseline}

# ============================================================
# TEST 1: num_ctx
# ============================================================
print("\n" + "=" * 70)
print("TEST 1: num_ctx")
print("=" * 70)

results_num_ctx = []
for ctx in [2048, 4096, 8192, 16384, 32768]:
    unload_model()
    time.sleep(2)
    opts = {"num_ctx": ctx}
    warmup(opts.copy())
    r = run_test(f"num_ctx={ctx}", opts.copy())
    results_num_ctx.append(r)

all_results["num_ctx"] = results_num_ctx

# ============================================================
# TEST 2: num_batch
# ============================================================
print("\n" + "=" * 70)
print("TEST 2: num_batch")
print("=" * 70)

results_num_batch = []
for batch in [128, 256, 512, 1024]:
    unload_model()
    time.sleep(2)
    opts = {"num_ctx": 32768, "num_batch": batch}
    warmup(opts.copy())
    r = run_test(f"num_batch={batch}", opts.copy())
    results_num_batch.append(r)

all_results["num_batch"] = results_num_batch

# ============================================================
# TEST 3: num_gpu (nombre de layers sur GPU)
# ============================================================
print("\n" + "=" * 70)
print("TEST 3: num_gpu (layers sur GPU)")
print("=" * 70)

# D'abord trouver le nombre total de layers
# Pour un modèle 32B, c'est typiquement ~64 layers. On teste 0, moitié, et max (999=toutes)
results_num_gpu = []
for ng, label in [(0, "num_gpu=0 (CPU only)"), (32, "num_gpu=32 (~50%)"), (999, "num_gpu=999 (100% GPU)")]:
    unload_model()
    time.sleep(2)
    opts = {"num_ctx": 32768, "num_gpu": ng}
    warmup(opts.copy())
    r = run_test(label, opts.copy())
    results_num_gpu.append(r)

all_results["num_gpu"] = results_num_gpu

# ============================================================
# TEST 4: use_mmap
# ============================================================
print("\n" + "=" * 70)
print("TEST 4: use_mmap")
print("=" * 70)

results_mmap = []
for mmap_val in [True, False]:
    unload_model()
    time.sleep(2)
    opts = {"num_ctx": 32768, "use_mmap": mmap_val}
    warmup(opts.copy())
    r = run_test(f"use_mmap={mmap_val}", opts.copy())
    results_mmap.append(r)

all_results["use_mmap"] = results_mmap

# ============================================================
# TEST 5: num_thread
# ============================================================
print("\n" + "=" * 70)
print("TEST 5: num_thread")
print("=" * 70)

results_threads = []
for nt, label in [(0, "num_thread=auto"), (32, "num_thread=32 (N/2)"), (64, "num_thread=64 (N)")]:
    unload_model()
    time.sleep(2)
    opts = {"num_ctx": 32768}
    if nt > 0:
        opts["num_thread"] = nt
    warmup(opts.copy())
    r = run_test(label, opts.copy())
    results_threads.append(r)

all_results["num_thread"] = results_threads

# ============================================================
# TEST 6: KV cache quantization (via OLLAMA_KV_CACHE_TYPE)
# Note: Ce paramètre se configure via variable d'env, pas via l'API.
# On le teste uniquement si supporté via l'option de l'API.
# ============================================================
print("\n" + "=" * 70)
print("TEST 6: Flash Attention")
print("=" * 70)

# Flash attention peut impacter les performances
results_fa = []
for fa_label, fa_prompt_suffix in [("sans flash_attention", ""), ("avec flash_attention (si supporté)", "")]:
    # Note: flash_attention est une variable d'env OLLAMA_FLASH_ATTENTION
    # On ne peut pas le changer à chaud, on note juste l'état actuel
    pass

# Tester avec num_predict plus grand pour voir l'impact sur la génération longue
print("\nTest supplémentaire: impact des paramètres sur génération longue (num_predict=500)")
results_long = []
for ctx in [4096, 8192, 32768]:
    unload_model()
    time.sleep(2)
    opts = {"num_ctx": ctx}
    warmup(opts.copy())
    r = run_test(f"long_gen num_ctx={ctx}", opts.copy(), num_predict=500)
    results_long.append(r)

all_results["long_generation"] = results_long

# ============================================================
# SAUVEGARDE
# ============================================================
with open(f"{OUTDIR}/phase3_all_results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

# ============================================================
# RÉSUMÉ FINAL
# ============================================================
print("\n\n" + "=" * 70)
print("RÉSUMÉ PHASE 3 — COMPARAISON À LA BASELINE")
print("=" * 70)

print(f"\nBaseline: prefill={baseline.get('prefill_tps','N/A')} t/s, "
      f"gen={baseline.get('gen_tps','N/A')} t/s, total={baseline.get('total_s','N/A')}s")

def print_section(title, results):
    print(f"\n--- {title} ---")
    print(f"  {'Config':<35} | {'Prefill t/s':>12} | {'Gen t/s':>10} | {'Total (s)':>10} | {'VRAM':>20}")
    print("  " + "-" * 95)
    for r in results:
        if "error" in r and isinstance(r.get("error"), str):
            print(f"  {r.get('label','?'):<35} | {'ERREUR':>12} |")
        else:
            vram_short = r.get('vram', 'N/A').split('\n')[0] if r.get('vram') else 'N/A'
            print(f"  {r.get('label','?'):<35} | {r.get('prefill_tps','N/A'):>12} | {r.get('gen_tps','N/A'):>10} | {r.get('total_s','N/A'):>10} | {vram_short:>20}")

print_section("num_ctx", results_num_ctx)
print_section("num_batch", results_num_batch)
print_section("num_gpu (layers)", results_num_gpu)
print_section("use_mmap", results_mmap)
print_section("num_thread", results_threads)
print_section("Long generation (num_predict=500)", results_long)

print(f"\nRésultats sauvés dans {OUTDIR}/phase3_all_results.json")
