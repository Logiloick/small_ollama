#!/usr/bin/env python3
"""
Phase 6 — Multi-GPU avec OLLAMA_SCHED_SPREAD=true
Script paramétrable : prend le nombre de GPU en argument.
Exécute baseline mono-session + concurrence, sauve JSON + rapport MD.

Usage: python3 bench_phase6_spread.py <num_gpu>
Exemple: python3 bench_phase6_spread.py 2
"""

import json
import requests
import time
import subprocess
import os
import sys
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================
MODEL = "granite4:small-h"
API = "http://localhost:11434/api/generate"
NUM_CTX = 32768
RUNS = 3

# Parse argument
if len(sys.argv) < 2:
    print("Usage: python3 bench_phase6_spread.py <num_gpu>")
    print("Exemple: python3 bench_phase6_spread.py 2")
    sys.exit(1)

NUM_GPU = int(sys.argv[1])
assert NUM_GPU in (2, 4, 8), f"num_gpu doit être 2, 4 ou 8 (reçu: {NUM_GPU})"

DEVICES = ",".join(str(i) for i in range(NUM_GPU))
OUTDIR = f"/root/small_ollama/H100/phase6_spread_results/{NUM_GPU}gpu"
os.makedirs(OUTDIR, exist_ok=True)

# Référence baseline 1 GPU (Phase 2)
REF_1GPU_PREFILL = 3120  # t/s max
REF_1GPU_GEN = 84.24     # t/s

# Résultats sans spread (Phase 6 précédente) pour comparaison
REF_NO_SPREAD = {
    2: {"prefill": 2954, "gen": 84.32},
    4: {"prefill": 2971, "gen": 84.37},
    8: {"prefill": 2952, "gen": 84.68},
}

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


# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================
def make_prompt(target_tokens):
    target_chars = target_tokens * 4
    base = "Based on the following technical documentation, provide a brief summary:\n\n"
    text = base
    while len(text) < target_chars:
        text += FILLER_BLOCK
    return text[:target_chars]


def get_vram():
    """VRAM par GPU (texte)"""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return result.stdout.strip()


def get_vram_per_gpu():
    """VRAM par GPU (dict {index: MiB})"""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    vram = {}
    for line in result.stdout.strip().split('\n'):
        if line.strip():
            parts = line.strip().split(',')
            if len(parts) == 2:
                idx = int(parts[0].strip())
                mem = int(parts[1].strip())
                vram[idx] = mem
    return vram


def get_vram_total():
    """Total VRAM across all visible GPUs"""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    total = sum(int(x.strip()) for x in result.stdout.strip().split('\n') if x.strip())
    return total


def restart_ollama(num_parallel=1):
    """Écrire override systemd avec SPREAD=true et redémarrer"""
    override = '[Service]\n'
    override += f'Environment="CUDA_VISIBLE_DEVICES={DEVICES}"\n'
    override += 'Environment="OLLAMA_SCHED_SPREAD=true"\n'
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
    print("  Warmup...", end=" ", flush=True)
    run_request("Hello", num_predict=5)
    time.sleep(2)
    print("OK")


# ============================================================
# DÉMARRAGE
# ============================================================
print("=" * 70)
print(f"PHASE 6 — {NUM_GPU} GPU AVEC OLLAMA_SCHED_SPREAD=true")
print(f"Devices: {DEVICES}")
print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# Restart avec spread activé
print(f"\nRedémarrage Ollama ({NUM_GPU} GPU, SPREAD=true, NUM_PARALLEL=1)...")
if not restart_ollama(num_parallel=1):
    print("ÉCHEC du redémarrage Ollama!")
    sys.exit(1)
print("Ollama démarré.")

warmup()

# ============================================================
# ÉTAPE 1 : VÉRIFICATION DISTRIBUTION VRAM
# ============================================================
print("\n" + "=" * 70)
print("VÉRIFICATION DISTRIBUTION VRAM")
print("=" * 70)

vram_after_warmup = get_vram_per_gpu()
vram_text = get_vram()
print(f"\nVRAM par GPU après warmup :\n{vram_text}")

# Vérifier que le modèle est réparti
active_gpus = [idx for idx in range(NUM_GPU) if vram_after_warmup.get(idx, 0) > 1000]
print(f"\nGPU avec >1 Go VRAM : {active_gpus}")
if len(active_gpus) >= 2:
    print(f"  => Modèle distribué sur {len(active_gpus)} GPU ✓")
else:
    print(f"  => ATTENTION : Modèle potentiellement NON distribué (seulement {len(active_gpus)} GPU actif)")

vram_distribution = {str(k): v for k, v in vram_after_warmup.items()}

# ============================================================
# PARTIE A : BASELINE MONO-SESSION
# ============================================================
print("\n\n" + "=" * 70)
print(f"BASELINE MONO-SESSION — {NUM_GPU} GPU spread")
print("=" * 70)

# --- Test 1: Prefill ramp-up ---
print("\n" + "=" * 70)
print(f"TEST 1: MONTÉE EN PUISSANCE PREFILL ({NUM_GPU} GPU spread)")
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
        med["all_runs"] = valid
        prefill_results.append(med)
        print(f"  MÉDIANE: prefill={med['prefill_tps']} t/s, gen={med['gen_tps']} t/s")
    else:
        prefill_results.append({"target_input_tokens": size, "error": "all failed"})
        break

# --- Test 2: Gen ramp-up ---
print("\n" + "=" * 70)
print(f"TEST 2: MONTÉE EN PUISSANCE GÉNÉRATION ({NUM_GPU} GPU spread)")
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
        med["all_runs"] = valid
        gen_results.append(med)
        print(f"  MÉDIANE: gen={med['gen_tps']} t/s, tokens={med['eval_count']}")
    else:
        gen_results.append({"target_output_tokens": size, "error": "all failed"})
        break

# Sauver baseline
with open(f"{OUTDIR}/baseline_prefill.json", "w") as f:
    json.dump(prefill_results, f, indent=2)
with open(f"{OUTDIR}/baseline_generation.json", "w") as f:
    json.dump(gen_results, f, indent=2)

# VRAM après baseline
vram_after_baseline = get_vram_per_gpu()

# Résumé baseline
print("\n\n" + "=" * 70)
print(f"RÉSUMÉ BASELINE {NUM_GPU} GPU spread")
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
# PARTIE B : CONCURRENCE
# ============================================================
print("\n\n" + "=" * 70)
print(f"CONCURRENCE — {NUM_GPU} GPU spread")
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
        return {"session_id": session_id, "error": str(e), "wall_time_s": round(time.time() - start_time, 3)}

    if "error" in data:
        return {"session_id": session_id, "error": data["error"], "wall_time_s": round(time.time() - start_time, 3)}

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


concurrency_levels = [1, 2, 4, 8, 16]
conc_results = {}

for N in concurrency_levels:
    print(f"\n{'='*70}")
    print(f"CONCURRENCE : {N} session(s) — {NUM_GPU} GPU spread (OLLAMA_NUM_PARALLEL={N})")
    print(f"{'='*70}")

    print(f"  Redémarrage Ollama (NUM_PARALLEL={N}, SPREAD=true)...", end=" ", flush=True)
    if restart_ollama(num_parallel=N):
        print("OK")
    else:
        print("ÉCHEC")
        conc_results[N] = {"error": "restart failed"}
        continue

    warmup()
    vram_pre = get_vram()
    print(f"  VRAM pré-test:\n  {vram_pre}")

    run_data = []
    for run in range(1, RUNS + 1):
        print(f"\n  --- Run {run}/{RUNS} ({N} sessions simultanées) ---")

        with ThreadPoolExecutor(max_workers=N) as executor:
            futures = {executor.submit(run_single_request_conc, i+1): i+1 for i in range(N)}
            sessions = []
            for future in as_completed(futures):
                sessions.append(future.result())
        sessions.sort(key=lambda x: x.get("session_id", 0))

        # Afficher résultat par session
        for s in sessions:
            if "error" in s:
                print(f"    Session {s['session_id']}: ERREUR — {s['error'][:60]}")
            else:
                print(f"    Session {s['session_id']}: prefill={s['prefill_tps']:>8.2f} t/s, "
                      f"gen={s['gen_tps']:>6.2f} t/s, "
                      f"eval_count={s['eval_count']}, "
                      f"total={s['total_s']:.3f}s, wall={s['wall_time_s']:.3f}s")

        valid = [s for s in sessions if "error" not in s]
        errors = [s for s in sessions if "error" in s]

        if valid:
            total_gen = sum(s["gen_tps"] for s in valid)
            total_prefill = sum(s["prefill_tps"] for s in valid)
            avg_gen = statistics.mean(s["gen_tps"] for s in valid)
            max_wall = max(s["wall_time_s"] for s in valid)
            vram = get_vram_total()
            vram_detail = get_vram_per_gpu()
            print(f"    => Throughput total: gen={total_gen:.1f} t/s, prefill={total_prefill:.1f} t/s")
            print(f"    => VRAM total={vram} MiB | Détail: {vram_detail}")

            run_data.append({
                "run": run,
                "sessions": sessions,
                "num_valid": len(valid),
                "num_errors": len(errors),
                "total_throughput_gen": round(total_gen, 2),
                "total_throughput_prefill": round(total_prefill, 2),
                "avg_gen_per_session": round(avg_gen, 2),
                "max_wall_time": round(max_wall, 3),
                "vram_total_mib": vram,
                "vram_per_gpu": {str(k): v for k, v in vram_detail.items()},
            })
        else:
            print(f"    => TOUTES LES SESSIONS ONT ÉCHOUÉ")
            vram = get_vram_total()
            run_data.append({
                "run": run,
                "sessions": sessions,
                "num_valid": 0,
                "num_errors": len(errors),
                "error": "all sessions failed",
                "vram_total_mib": vram,
            })

    conc_results[N] = run_data

# Sauver concurrence
with open(f"{OUTDIR}/concurrence.json", "w") as f:
    json.dump(conc_results, f, indent=2, default=str)

# ============================================================
# RÉSUMÉ CONCURRENCE
# ============================================================
print("\n\n" + "=" * 70)
print(f"RÉSUMÉ CONCURRENCE {NUM_GPU} GPU spread")
print("=" * 70)

print(f"\n{'Sessions':>8} | {'Gen/sess (t/s)':>15} | {'Throughput gen':>15} | {'Dégr. vs 1 sess':>17} | {'VRAM total':>12} | {'Wall (s)':>10}")
print("-" * 95)

baseline_spread_gen = None
for N in concurrency_levels:
    runs = conc_results.get(N, [])
    if isinstance(runs, dict) or not runs:
        print(f"{N:>8} | {'ERREUR':>15} |")
        continue

    valid_runs = [r for r in runs if "error" not in r]
    if not valid_runs:
        print(f"{N:>8} | {'OOM/ERREUR':>15} |")
        continue

    med_avg_gen = statistics.median(r["avg_gen_per_session"] for r in valid_runs)
    med_throughput = statistics.median(r["total_throughput_gen"] for r in valid_runs)
    med_wall = statistics.median(r["max_wall_time"] for r in valid_runs)
    max_vram = max(r["vram_total_mib"] for r in valid_runs)

    if baseline_spread_gen is None:
        baseline_spread_gen = med_avg_gen
        degr = "—"
    else:
        degr = f"{(1 - med_avg_gen / baseline_spread_gen) * 100:.1f}%"

    print(f"{N:>8} | {med_avg_gen:>15.1f} | {med_throughput:>15.1f} | {degr:>17} | {max_vram:>12} | {med_wall:>10.3f}")

# Détail par session (TOUTES les sessions, pas juste la médiane)
print("\n\nDÉTAIL PAR SESSION — TOUS LES RUNS")
print("=" * 70)
for N in concurrency_levels:
    runs = conc_results.get(N, [])
    if isinstance(runs, dict) or not runs:
        continue

    for run_data in runs:
        if "error" in run_data and run_data.get("num_valid", 0) == 0:
            print(f"\n--- {N} session(s), Run {run_data['run']}: TOUTES ERREURS ---")
            continue

        print(f"\n--- {N} session(s), Run {run_data['run']} ---")
        print(f"  {'Session':>8} | {'Prefill t/s':>12} | {'Gen t/s':>10} | {'Tokens gen':>10} | {'Total (s)':>10} | {'Wall (s)':>10}")
        print("  " + "-" * 75)
        for s in run_data.get("sessions", []):
            if "error" in s:
                print(f"  {s['session_id']:>8} | {'ERREUR':>12} | {s.get('error','')[:50]}")
            else:
                print(f"  {s['session_id']:>8} | {s['prefill_tps']:>12.2f} | {s['gen_tps']:>10.2f} | {s['eval_count']:>10} | {s['total_s']:>10.3f} | {s['wall_time_s']:>10.3f}")

        if run_data.get("num_valid", 0) > 0:
            print(f"  Throughput total: gen={run_data['total_throughput_gen']:.1f} t/s, prefill={run_data['total_throughput_prefill']:.1f} t/s")
            print(f"  VRAM total: {run_data['vram_total_mib']} MiB")


# ============================================================
# GÉNÉRATION DU RAPPORT MD
# ============================================================
print("\n\nGénération du rapport Markdown...")

report_file = f"/root/small_ollama/H100/phase6_{NUM_GPU}gpu_spread_rapport.md"
ref_ns = REF_NO_SPREAD.get(NUM_GPU, {})

lines = []
lines.append(f"# Phase 6 — {NUM_GPU} GPU avec OLLAMA_SCHED_SPREAD=true")
lines.append(f"")
lines.append(f"**Date** : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
lines.append(f"**Config** : CUDA_VISIBLE_DEVICES={DEVICES}, OLLAMA_SCHED_SPREAD=true")
lines.append(f"**Modèle** : {MODEL}")
lines.append(f"**Protocole** : {RUNS} runs par point, médiane reportée")
lines.append(f"")
lines.append(f"---")
lines.append(f"")

# Distribution VRAM
lines.append(f"## Distribution VRAM après warmup")
lines.append(f"")
lines.append(f"| GPU | VRAM (MiB) |")
lines.append(f"|-----|-----------|")
for idx in range(NUM_GPU):
    v = vram_after_warmup.get(idx, 0)
    lines.append(f"| {idx} | {v} |")
total_vram_warmup = sum(vram_after_warmup.get(i, 0) for i in range(NUM_GPU))
lines.append(f"| **Total** | **{total_vram_warmup}** |")
lines.append(f"")

if len(active_gpus) >= 2:
    lines.append(f"Modèle distribué sur {len(active_gpus)} GPU.")
else:
    lines.append(f"**ATTENTION** : Modèle NON distribué ({len(active_gpus)} GPU actif seulement).")
lines.append(f"")
lines.append(f"---")
lines.append(f"")

# Baseline prefill
lines.append(f"## Baseline mono-session — Prefill ramp-up")
lines.append(f"")
lines.append(f"Sortie fixée à 50 tokens.")
lines.append(f"")
lines.append(f"| Input tokens | Prefill (t/s) | Gen (t/s) | TTFT (s) | Total (s) |")
lines.append(f"|---|---|---|---|---|")
for r in prefill_results:
    if "error" in r:
        lines.append(f"| {r['target_input_tokens']} | ERREUR | — | — | — |")
    else:
        lines.append(f"| {r['target_input_tokens']} | {r['prefill_tps']} | {r['gen_tps']} | {r['ttft_s']} | {r['total_s']} |")
lines.append(f"")

# Comparaison avec ref
lines.append(f"### Comparaison prefill (à ~500 tokens)")
lines.append(f"")
lines.append(f"| Config | Prefill (t/s) | Scaling |")
lines.append(f"|---|---|---|")
lines.append(f"| 1 GPU (ref) | {REF_1GPU_PREFILL} | 1.00× |")
if ref_ns:
    lines.append(f"| {NUM_GPU} GPU sans spread | {ref_ns['prefill']} | {ref_ns['prefill']/REF_1GPU_PREFILL:.2f}× |")
# Find ~500 token result
p500 = next((r for r in prefill_results if r.get("target_input_tokens") == 500 and "error" not in r), None)
if p500:
    lines.append(f"| {NUM_GPU} GPU spread | {p500['prefill_tps']} | {p500['prefill_tps']/REF_1GPU_PREFILL:.2f}× |")
lines.append(f"")

# Baseline generation
lines.append(f"## Baseline mono-session — Génération ramp-up")
lines.append(f"")
lines.append(f"Prompt court, sortie croissante.")
lines.append(f"")
lines.append(f"| Target tokens | Tokens réels | Gen (t/s) | Prefill (t/s) | Total (s) |")
lines.append(f"|---|---|---|---|---|")
for r in gen_results:
    if "error" in r:
        lines.append(f"| {r['target_output_tokens']} | ERREUR | — | — | — |")
    else:
        lines.append(f"| {r['target_output_tokens']} | {r['eval_count']} | {r['gen_tps']} | {r['prefill_tps']} | {r['total_s']} |")
lines.append(f"")

# Comparaison gen
lines.append(f"### Comparaison génération (50 tokens)")
lines.append(f"")
lines.append(f"| Config | Gen (t/s) | Scaling |")
lines.append(f"|---|---|---|")
lines.append(f"| 1 GPU (ref) | {REF_1GPU_GEN} | 1.00× |")
if ref_ns:
    lines.append(f"| {NUM_GPU} GPU sans spread | {ref_ns['gen']} | {ref_ns['gen']/REF_1GPU_GEN:.2f}× |")
g50 = next((r for r in gen_results if r.get("target_output_tokens") == 50 and "error" not in r), None)
if g50:
    lines.append(f"| {NUM_GPU} GPU spread | {g50['gen_tps']} | {g50['gen_tps']/REF_1GPU_GEN:.2f}× |")
lines.append(f"")
lines.append(f"---")
lines.append(f"")

# Concurrence — résumé
lines.append(f"## Concurrence — Résumé")
lines.append(f"")
lines.append(f"Prompt ~500 tokens, sortie 50 tokens, {RUNS} runs par niveau.")
lines.append(f"")
lines.append(f"| Sessions | Gen/sess (t/s) | Throughput total (t/s) | Dégr. vs 1 sess | VRAM total (MiB) | Statut |")
lines.append(f"|---|---|---|---|---|---|")

baseline_spread_gen_md = None
for N in concurrency_levels:
    runs = conc_results.get(N, [])
    if isinstance(runs, dict) or not runs:
        lines.append(f"| {N} | ERREUR | — | — | — | ERREUR |")
        continue

    valid_runs = [r for r in runs if "error" not in r]
    if not valid_runs:
        # Check if OOM
        all_sessions = []
        for r in runs:
            all_sessions.extend(r.get("sessions", []))
        has_oom = any("out of memory" in s.get("error", "").lower() for s in all_sessions if "error" in s)
        status = "OOM" if has_oom else "ERREUR"
        vram_val = runs[0].get("vram_total_mib", "?") if runs else "?"
        lines.append(f"| {N} | {status} | — | — | {vram_val} | {status} |")
        continue

    med_avg_gen = statistics.median(r["avg_gen_per_session"] for r in valid_runs)
    med_throughput = statistics.median(r["total_throughput_gen"] for r in valid_runs)
    max_vram = max(r["vram_total_mib"] for r in valid_runs)

    if baseline_spread_gen_md is None:
        baseline_spread_gen_md = med_avg_gen
        degr = "—"
    else:
        degr = f"-{(1 - med_avg_gen / baseline_spread_gen_md) * 100:.1f}%"

    lines.append(f"| {N} | {med_avg_gen:.1f} | {med_throughput:.1f} | {degr} | {max_vram} | OK |")

lines.append(f"")
lines.append(f"---")
lines.append(f"")

# Concurrence — détail par session
lines.append(f"## Concurrence — Détail par session")
lines.append(f"")
lines.append(f"Résultats individuels de chaque session, pour chaque run.")
lines.append(f"")

for N in concurrency_levels:
    runs = conc_results.get(N, [])
    if isinstance(runs, dict) or not runs:
        continue

    lines.append(f"### {N} session(s) simultanée(s)")
    lines.append(f"")

    for run_data in runs:
        if isinstance(run_data, dict) and "error" in run_data and run_data.get("num_valid", 0) == 0:
            lines.append(f"**Run {run_data['run']}** : Toutes les sessions ont échoué.")
            lines.append(f"")
            continue

        lines.append(f"**Run {run_data['run']}**")
        lines.append(f"")
        lines.append(f"| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |")
        lines.append(f"|---|---|---|---|---|---|")
        for s in run_data.get("sessions", []):
            if "error" in s:
                lines.append(f"| {s['session_id']} | ERREUR | — | — | — | {s.get('wall_time_s', '?')} |")
            else:
                lines.append(f"| {s['session_id']} | {s['prefill_tps']} | {s['gen_tps']} | {s['eval_count']} | {s['total_s']} | {s['wall_time_s']} |")

        if run_data.get("num_valid", 0) > 0:
            lines.append(f"")
            lines.append(f"Throughput total : gen={run_data['total_throughput_gen']} t/s, prefill={run_data['total_throughput_prefill']} t/s")
            lines.append(f"VRAM total : {run_data['vram_total_mib']} MiB")
            if "vram_per_gpu" in run_data:
                vram_strs = [f"GPU{k}={v}" for k, v in sorted(run_data["vram_per_gpu"].items())]
                lines.append(f"VRAM détail : {', '.join(vram_strs)}")
        lines.append(f"")

lines.append(f"---")
lines.append(f"")
lines.append(f"## Fichiers de données")
lines.append(f"")
lines.append(f"- `{OUTDIR}/baseline_prefill.json`")
lines.append(f"- `{OUTDIR}/baseline_generation.json`")
lines.append(f"- `{OUTDIR}/concurrence.json`")

report_content = "\n".join(lines)
with open(report_file, "w") as f:
    f.write(report_content)

print(f"Rapport sauvé : {report_file}")
print(f"Données JSON : {OUTDIR}/")

# Sauver aussi un résumé JSON
summary = {
    "num_gpu": NUM_GPU,
    "devices": DEVICES,
    "spread": True,
    "date": datetime.now().isoformat(),
    "vram_distribution": vram_distribution,
    "baseline_prefill": prefill_results,
    "baseline_generation": gen_results,
    "concurrence": {str(k): v for k, v in conc_results.items()},
}
with open(f"{OUTDIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(f"\nTerminé — {NUM_GPU} GPU spread.")
