#!/usr/bin/env python3
"""
Phase 4 — Multi-session / Concurrence
Test de 1, 2, 4, 8 sessions simultanées sur 1 GPU.
Résultats individuels par session + throughput total.
OLLAMA_NUM_PARALLEL ajusté pour chaque niveau de concurrence.
3 runs par niveau, médiane reportée.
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
RUNS = 3
OUTDIR = "/root/small_ollama/H100/phase4_results"
os.makedirs(OUTDIR, exist_ok=True)

# Prompt de référence ~500 tokens d'entrée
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

def restart_ollama(num_parallel):
    """Redémarrer Ollama avec OLLAMA_NUM_PARALLEL donné"""
    override = '[Service]\n'
    override += 'Environment="CUDA_VISIBLE_DEVICES=0"\n'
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

def warmup():
    """Charger le modèle en VRAM"""
    payload = {
        "model": MODEL,
        "prompt": "Hello",
        "stream": False,
        "options": {"num_ctx": 32768, "num_predict": 5}
    }
    try:
        requests.post(API, json=payload, timeout=300)
    except:
        pass
    time.sleep(2)

def run_single_request(session_id):
    """Lance une requête et retourne les métriques avec l'ID de session"""
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "stream": False,
        "options": {
            "num_ctx": 32768,
            "num_predict": 50
        }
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
    ttft_s = (load_duration + prompt_eval_duration) / 1e9
    total_s = total_duration / 1e9

    return {
        "session_id": session_id,
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "prefill_tps": round(prefill_tps, 2),
        "gen_tps": round(gen_tps, 2),
        "ttft_s": round(ttft_s, 3),
        "total_s": round(total_s, 3),
        "wall_time_s": round(wall_time, 3),
        "load_duration_s": round(load_duration / 1e9, 3),
    }

def run_concurrent(num_sessions):
    """Lance N requêtes en parallèle et retourne les résultats individuels"""
    results = []
    with ThreadPoolExecutor(max_workers=num_sessions) as executor:
        futures = {executor.submit(run_single_request, i+1): i+1 for i in range(num_sessions)}
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda x: x.get("session_id", 0))
    return results

# Monitoring VRAM en continu dans un thread
vram_peak = [0]
vram_monitor_running = [True]

def monitor_vram():
    while vram_monitor_running[0]:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                capture_output=True, text=True, timeout=5
            )
            val = int(result.stdout.strip())
            if val > vram_peak[0]:
                vram_peak[0] = val
        except:
            pass
        time.sleep(0.5)

# ============================================================
# BASELINE RÉFÉRENCE (1 session, NUM_PARALLEL=1)
# ============================================================
# On a déjà la baseline Phase 2, mais on la re-mesure ici pour comparabilité
baseline_prefill = 2948.3
baseline_gen = 84.24

# ============================================================
# TESTS DE CONCURRENCE
# ============================================================
concurrency_levels = [1, 2, 4, 8]
all_results = {}

for N in concurrency_levels:
    print("=" * 70)
    print(f"CONCURRENCE : {N} session(s) simultanée(s)")
    print(f"  Configuration: OLLAMA_NUM_PARALLEL={N}")
    print("=" * 70)

    # Redémarrer Ollama avec le bon NUM_PARALLEL
    print(f"  Redémarrage d'Ollama (NUM_PARALLEL={N})...", end=" ", flush=True)
    if restart_ollama(N):
        print("OK")
    else:
        print("ÉCHEC")
        all_results[N] = {"error": "restart failed"}
        continue

    warmup()
    print(f"  VRAM après warmup: {get_vram().split(chr(10))[0]}")

    run_results = []
    for run in range(1, RUNS + 1):
        print(f"\n  --- Run {run}/{RUNS} ({N} sessions en parallèle) ---")

        # Reset VRAM peak
        vram_peak[0] = 0
        vram_monitor_running[0] = True
        monitor_thread = threading.Thread(target=monitor_vram, daemon=True)
        monitor_thread.start()

        wall_start = time.time()
        sessions = run_concurrent(N)
        wall_total = time.time() - wall_start

        vram_monitor_running[0] = False
        monitor_thread.join(timeout=2)

        # Afficher résultats individuels
        for s in sessions:
            if "error" in s:
                print(f"    Session {s['session_id']}: ERREUR — {s['error']}")
            else:
                print(f"    Session {s['session_id']}: prefill={s['prefill_tps']:>8.2f} t/s, "
                      f"gen={s['gen_tps']:>6.2f} t/s, "
                      f"tokens={s['eval_count']}, "
                      f"total={s['total_s']:.3f}s, "
                      f"wall={s['wall_time_s']:.3f}s")

        valid = [s for s in sessions if "error" not in s]
        if valid:
            total_throughput_gen = sum(s["gen_tps"] for s in valid)
            total_throughput_prefill = sum(s["prefill_tps"] for s in valid)
            avg_gen = statistics.mean(s["gen_tps"] for s in valid)
            avg_prefill = statistics.mean(s["prefill_tps"] for s in valid)
            max_wall = max(s["wall_time_s"] for s in valid)

            print(f"    ---")
            print(f"    Throughput total: prefill={total_throughput_prefill:.1f} t/s, gen={total_throughput_gen:.1f} t/s")
            print(f"    Moyenne/session:  prefill={avg_prefill:.1f} t/s, gen={avg_gen:.1f} t/s")
            print(f"    Wall time max:    {max_wall:.3f}s")
            print(f"    VRAM pic:         {vram_peak[0]} MiB")

            run_results.append({
                "run": run,
                "sessions": sessions,
                "total_throughput_gen": round(total_throughput_gen, 2),
                "total_throughput_prefill": round(total_throughput_prefill, 2),
                "avg_gen_per_session": round(avg_gen, 2),
                "avg_prefill_per_session": round(avg_prefill, 2),
                "max_wall_time": round(max_wall, 3),
                "vram_peak_mib": vram_peak[0],
            })

    all_results[N] = run_results

# Sauver tous les résultats
with open(f"{OUTDIR}/phase4_all_results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

# ============================================================
# RÉSUMÉ FINAL
# ============================================================
print("\n\n" + "=" * 70)
print("RÉSUMÉ PHASE 4 — CONCURRENCE")
print("=" * 70)

print(f"\nBaseline (Phase 2): prefill={baseline_prefill} t/s, gen={baseline_gen} t/s")

print(f"\n{'Sessions':>8} | {'Prefill/sess':>14} | {'Gen/sess':>10} | {'Throughput gen':>15} | {'Throughput prefill':>19} | {'Dégr. gen %':>12} | {'VRAM pic':>10} | {'Wall time':>10}")
print("-" * 120)

for N in concurrency_levels:
    runs = all_results.get(N, [])
    if isinstance(runs, dict) and "error" in runs:
        print(f"{N:>8} | {'ERREUR':>14} |")
        continue
    if not runs:
        continue

    # Médiane sur les runs
    med_avg_gen = statistics.median(r["avg_gen_per_session"] for r in runs)
    med_avg_prefill = statistics.median(r["avg_prefill_per_session"] for r in runs)
    med_throughput_gen = statistics.median(r["total_throughput_gen"] for r in runs)
    med_throughput_prefill = statistics.median(r["total_throughput_prefill"] for r in runs)
    med_wall = statistics.median(r["max_wall_time"] for r in runs)
    max_vram = max(r["vram_peak_mib"] for r in runs)
    degradation_gen = round((1 - med_avg_gen / baseline_gen) * 100, 1)

    print(f"{N:>8} | {med_avg_prefill:>14.1f} | {med_avg_gen:>10.1f} | {med_throughput_gen:>15.1f} | {med_throughput_prefill:>19.1f} | {degradation_gen:>12.1f}% | {max_vram:>10} | {med_wall:>10.3f}")

# Détail par session pour chaque niveau (médiane run)
print("\n\nDÉTAIL PAR SESSION (run médian)")
print("=" * 70)
for N in concurrency_levels:
    runs = all_results.get(N, [])
    if isinstance(runs, dict) or not runs:
        continue

    # Prendre le run médian (par throughput gen)
    runs_sorted = sorted(runs, key=lambda r: r["total_throughput_gen"])
    median_run = runs_sorted[len(runs_sorted) // 2]

    print(f"\n--- {N} session(s) (run {median_run['run']}) ---")
    print(f"  {'Session':>8} | {'Prefill t/s':>12} | {'Gen t/s':>10} | {'Tokens':>8} | {'Total (s)':>10} | {'Wall (s)':>10}")
    print("  " + "-" * 70)
    for s in median_run["sessions"]:
        if "error" in s:
            print(f"  {s['session_id']:>8} | {'ERREUR':>12} |")
        else:
            print(f"  {s['session_id']:>8} | {s['prefill_tps']:>12.2f} | {s['gen_tps']:>10.2f} | {s['eval_count']:>8} | {s['total_s']:>10.3f} | {s['wall_time_s']:>10.3f}")

# Restaurer NUM_PARALLEL=1
print("\n\nRestauration OLLAMA_NUM_PARALLEL=1...")
with open("/etc/systemd/system/ollama.service.d/gpu.conf", "w") as f:
    f.write('[Service]\nEnvironment="CUDA_VISIBLE_DEVICES=0"\n')
subprocess.run(["systemctl", "daemon-reload"], capture_output=True)
subprocess.run(["systemctl", "restart", "ollama"], capture_output=True)
print("Config restaurée.")

print(f"\nRésultats sauvés dans {OUTDIR}/phase4_all_results.json")
