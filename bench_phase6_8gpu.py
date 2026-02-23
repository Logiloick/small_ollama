#!/usr/bin/env python3
"""
Phase 6a — Baseline + config optimale sur 2 GPU
Même tests que Phase 2 (prefill ramp-up + gen ramp-up) sur 2 GPU.
Puis Phase 6b — Concurrence sur 2 GPU (1, 2, 4, 8 sessions).
"""

import json
import requests
import time
import subprocess
import os
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = "granite4:small-h"
API = "http://localhost:11434/api/generate"
NUM_CTX = 32768
RUNS = 3
OUTDIR = "/root/benchmark-granite/phase6_8gpu_results"
os.makedirs(OUTDIR, exist_ok=True)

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

def get_vram():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return result.stdout.strip()

def get_vram_total():
    """Get total VRAM used across all GPUs"""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    total = sum(int(x.strip()) for x in result.stdout.strip().split('\n') if x.strip())
    return total

def restart_ollama(num_parallel=1):
    override = '[Service]\n'
    override += 'Environment="CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7"\n'
    override += f'Environment="OLLAMA_NUM_PARALLEL={num_parallel}"\n'

    os.makedirs("/etc/systemd/system/ollama.service.d", exist_ok=True)
    with open("/etc/systemd/system/ollama.service.d/gpu.conf", "w") as f:
        f.write(override)

    subprocess.run(["systemctl", "daemon-reload"], capture_output=True)
    subprocess.run(["systemctl", "stop", "ollama"], capture_output=True)
    time.sleep(3)
    subprocess.run(["systemctl", "start", "ollama"], capture_output=True)
    time.sleep(3)

    for _ in range(30):
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=5)
            if r.status_code == 200:
                return True
        except:
            pass
        time.sleep(1)
    return False

def run_request(prompt, num_predict=-1, num_ctx=NUM_CTX):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": num_ctx}
    }
    if num_predict > 0:
        payload["options"]["num_predict"] = num_predict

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
    keys = ["prompt_eval_count", "eval_count", "prefill_tps", "gen_tps", "ttft_s", "total_s"]
    med = {}
    for k in keys:
        values = [r[k] for r in results_list if k in r]
        if values:
            med[k] = round(statistics.median(values), 2)
    return med

def warmup():
    run_request("Hello", num_predict=5)
    time.sleep(2)

# ============================================================
# PARTIE A : BASELINE 2 GPU (mono-session)
# ============================================================
print("=" * 70)
print("PHASE 6a — BASELINE 2 GPU (mono-session)")
print("=" * 70)

warmup()
print(f"VRAM après warmup: {get_vram()}")
print(f"VRAM totale utilisée: {get_vram_total()} MiB")
print()

# --- Test 1: Prefill ramp-up ---
print("=" * 70)
print("TEST 1: MONTÉE EN PUISSANCE PREFILL (2 GPU)")
print("=" * 70)

input_sizes = [100, 500, 1000, 2000, 4000, 8000, 16000]
prefill_results = []

for size in input_sizes:
    prompt = make_prompt(size)
    print(f"\n--- Prompt ~{size} tokens (num_predict=50, {RUNS} runs) ---")
    runs = []
    for run in range(1, RUNS + 1):
        print(f"  Run {run}/{RUNS}...", end=" ", flush=True)
        r = run_request(prompt, num_predict=50)
        if "error" in r:
            print(f"ERREUR: {r['error']}")
        else:
            print(f"prefill={r['prefill_tps']} t/s ({r['prompt_eval_count']} tokens), "
                  f"gen={r['gen_tps']} t/s, total={r['total_s']}s")
        runs.append(r)

    valid = [r for r in runs if "error" not in r]
    if valid:
        med = median_metrics(valid)
        med["target_input_tokens"] = size
        prefill_results.append(med)
        print(f"  MÉDIANE: prefill={med['prefill_tps']} t/s, gen={med['gen_tps']} t/s")
    else:
        prefill_results.append({"target_input_tokens": size, "error": "all failed"})
        break

# --- Test 2: Generation ramp-up ---
print("\n" + "=" * 70)
print("TEST 2: MONTÉE EN PUISSANCE GÉNÉRATION (2 GPU)")
print("=" * 70)

prompt_gen = "Explain in great detail how modern computer processors work, covering architecture, pipelining, caching, branch prediction, and multi-core design."
output_sizes = [50, 200, 500, 1000, 2000, 4000]
gen_results = []

for size in output_sizes:
    print(f"\n--- num_predict={size} ({RUNS} runs) ---")
    runs = []
    for run in range(1, RUNS + 1):
        print(f"  Run {run}/{RUNS}...", end=" ", flush=True)
        r = run_request(prompt_gen, num_predict=size)
        if "error" in r:
            print(f"ERREUR: {r['error']}")
        else:
            print(f"prefill={r['prefill_tps']} t/s, gen={r['gen_tps']} t/s ({r['eval_count']} tokens), total={r['total_s']}s")
        runs.append(r)

    valid = [r for r in runs if "error" not in r]
    if valid:
        med = median_metrics(valid)
        med["target_output_tokens"] = size
        gen_results.append(med)
        print(f"  MÉDIANE: gen={med['gen_tps']} t/s, tokens={med['eval_count']}")
    else:
        gen_results.append({"target_output_tokens": size, "error": "all failed"})
        break

# Sauver résultats baseline
with open(f"{OUTDIR}/baseline_prefill.json", "w") as f:
    json.dump(prefill_results, f, indent=2)
with open(f"{OUTDIR}/baseline_generation.json", "w") as f:
    json.dump(gen_results, f, indent=2)

# Résumé baseline
print("\n\n" + "=" * 70)
print("RÉSUMÉ BASELINE 2 GPU")
print("=" * 70)

print(f"\n{'Input tokens':>14} | {'Prefill t/s':>12} | {'Gen t/s':>10} | {'TTFT (s)':>10} | {'Total (s)':>10}")
print("-" * 70)
for r in prefill_results:
    if "error" in r:
        print(f"{r['target_input_tokens']:>14} | {'ERREUR':>12} |")
    else:
        print(f"{r['target_input_tokens']:>14} | {r['prefill_tps']:>12} | {r['gen_tps']:>10} | {r['ttft_s']:>10} | {r['total_s']:>10}")

print(f"\n{'Target tokens':>14} | {'Actual tokens':>14} | {'Gen t/s':>10} | {'Prefill t/s':>12} | {'Total (s)':>10}")
print("-" * 75)
for r in gen_results:
    if "error" in r:
        print(f"{r['target_output_tokens']:>14} | {'ERREUR':>14} |")
    else:
        print(f"{r['target_output_tokens']:>14} | {r['eval_count']:>14} | {r['gen_tps']:>10} | {r['prefill_tps']:>12} | {r['total_s']:>10}")

# ============================================================
# PARTIE B : CONCURRENCE 2 GPU
# ============================================================
print("\n\n" + "=" * 70)
print("PHASE 6b — CONCURRENCE 2 GPU")
print("=" * 70)

PROMPT_CONC = make_prompt(500)

def run_single_request_conc(session_id):
    payload = {
        "model": MODEL,
        "prompt": PROMPT_CONC,
        "stream": False,
        "options": {"num_ctx": NUM_CTX, "num_predict": 50}
    }
    start_time = time.time()
    try:
        resp = requests.post(API, json=payload, timeout=600)
        data = resp.json()
    except Exception as e:
        return {"session_id": session_id, "error": str(e)}

    if "error" in data:
        return {"session_id": session_id, "error": data["error"]}

    wall_time = time.time() - start_time
    prompt_eval_count = data.get("prompt_eval_count", 0)
    prompt_eval_duration = data.get("prompt_eval_duration", 0)
    eval_count = data.get("eval_count", 0)
    eval_duration = data.get("eval_duration", 0)
    total_duration = data.get("total_duration", 0)
    load_duration = data.get("load_duration", 0)

    prefill_tps = (prompt_eval_count / (prompt_eval_duration / 1e9)) if prompt_eval_duration > 0 else 0
    gen_tps = (eval_count / (eval_duration / 1e9)) if eval_duration > 0 else 0

    return {
        "session_id": session_id,
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "prefill_tps": round(prefill_tps, 2),
        "gen_tps": round(gen_tps, 2),
        "ttft_s": round((load_duration + prompt_eval_duration) / 1e9, 3),
        "total_s": round(total_duration / 1e9, 3),
        "wall_time_s": round(wall_time, 3),
    }

# Baseline concurrence 1 GPU (pour comparaison)
baseline_1gpu_gen = 84.24

concurrency_levels = [1, 2, 4, 8, 16]
conc_results = {}

for N in concurrency_levels:
    print(f"\n{'='*70}")
    print(f"CONCURRENCE : {N} session(s) — 2 GPU (OLLAMA_NUM_PARALLEL={N})")
    print(f"{'='*70}")

    print(f"  Redémarrage Ollama (NUM_PARALLEL={N})...", end=" ", flush=True)
    if restart_ollama(num_parallel=N):
        print("OK")
    else:
        print("ÉCHEC")
        conc_results[N] = {"error": "restart failed"}
        continue

    warmup()
    print(f"  VRAM: {get_vram()}")

    run_data = []
    for run in range(1, RUNS + 1):
        print(f"\n  --- Run {run}/{RUNS} ({N} sessions) ---")

        with ThreadPoolExecutor(max_workers=N) as executor:
            futures = {executor.submit(run_single_request_conc, i+1): i+1 for i in range(N)}
            sessions = []
            for future in as_completed(futures):
                sessions.append(future.result())
        sessions.sort(key=lambda x: x.get("session_id", 0))

        for s in sessions:
            if "error" in s:
                print(f"    Session {s['session_id']}: ERREUR — {s['error']}")
            else:
                print(f"    Session {s['session_id']}: prefill={s['prefill_tps']:>8.2f} t/s, "
                      f"gen={s['gen_tps']:>6.2f} t/s, "
                      f"total={s['total_s']:.3f}s, wall={s['wall_time_s']:.3f}s")

        valid = [s for s in sessions if "error" not in s]
        if valid:
            total_gen = sum(s["gen_tps"] for s in valid)
            total_prefill = sum(s["prefill_tps"] for s in valid)
            avg_gen = statistics.mean(s["gen_tps"] for s in valid)
            max_wall = max(s["wall_time_s"] for s in valid)
            vram = get_vram_total()
            print(f"    Throughput total: gen={total_gen:.1f} t/s, prefill={total_prefill:.1f} t/s | VRAM total={vram} MiB")

            run_data.append({
                "run": run,
                "sessions": sessions,
                "total_throughput_gen": round(total_gen, 2),
                "total_throughput_prefill": round(total_prefill, 2),
                "avg_gen_per_session": round(avg_gen, 2),
                "max_wall_time": round(max_wall, 3),
                "vram_total_mib": vram,
            })

    conc_results[N] = run_data

# Sauver
with open(f"{OUTDIR}/concurrence_2gpu.json", "w") as f:
    json.dump(conc_results, f, indent=2, default=str)

# ============================================================
# RÉSUMÉ CONCURRENCE 2 GPU
# ============================================================
print("\n\n" + "=" * 70)
print("RÉSUMÉ CONCURRENCE 2 GPU")
print("=" * 70)

print(f"\n{'Sessions':>8} | {'Gen/sess (t/s)':>15} | {'Throughput gen':>15} | {'Dégr. vs 1 sess':>17} | {'VRAM total':>12} | {'Wall (s)':>10}")
print("-" * 95)

baseline_2gpu_gen = None
for N in concurrency_levels:
    runs = conc_results.get(N, [])
    if isinstance(runs, dict) or not runs:
        print(f"{N:>8} | {'ERREUR/OOM':>15} |")
        continue

    med_avg_gen = statistics.median(r["avg_gen_per_session"] for r in runs)
    med_throughput = statistics.median(r["total_throughput_gen"] for r in runs)
    med_wall = statistics.median(r["max_wall_time"] for r in runs)
    max_vram = max(r["vram_total_mib"] for r in runs)

    if baseline_2gpu_gen is None:
        baseline_2gpu_gen = med_avg_gen
        degr = "—"
    else:
        degr = f"{(1 - med_avg_gen / baseline_2gpu_gen) * 100:.1f}%"

    print(f"{N:>8} | {med_avg_gen:>15.1f} | {med_throughput:>15.1f} | {degr:>17} | {max_vram:>12} | {med_wall:>10.3f}")

# Détail par session
print("\n\nDÉTAIL PAR SESSION (run médian)")
print("=" * 70)
for N in concurrency_levels:
    runs = conc_results.get(N, [])
    if isinstance(runs, dict) or not runs:
        continue
    runs_sorted = sorted(runs, key=lambda r: r["total_throughput_gen"])
    median_run = runs_sorted[len(runs_sorted) // 2]

    print(f"\n--- {N} session(s) (run {median_run['run']}) ---")
    print(f"  {'Session':>8} | {'Prefill t/s':>12} | {'Gen t/s':>10} | {'Tokens':>8} | {'Total (s)':>10} | {'Wall (s)':>10}")
    print("  " + "-" * 70)
    for s in median_run["sessions"]:
        if "error" in s:
            print(f"  {s['session_id']:>8} | {'ERREUR':>12} |  {s.get('error','')[:40]}")
        else:
            print(f"  {s['session_id']:>8} | {s['prefill_tps']:>12.2f} | {s['gen_tps']:>10.2f} | {s['eval_count']:>8} | {s['total_s']:>10.3f} | {s['wall_time_s']:>10.3f}")

print(f"\nRésultats sauvés dans {OUTDIR}/")
