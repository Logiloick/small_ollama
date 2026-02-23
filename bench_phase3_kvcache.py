#!/usr/bin/env python3
"""
Phase 3 — Test KV cache quantization
Nécessite un redémarrage d'Ollama pour chaque valeur.
On teste avec le prompt moyen (~500 tokens) + un grand prompt (~8000 tokens) pour voir l'impact.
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

PROMPT_MEDIUM = make_prompt(500)
PROMPT_LARGE = make_prompt(8000)

def get_vram():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return result.stdout.strip()

def restart_ollama(kv_cache_type, flash_attention=False):
    """Redémarrer Ollama avec un type de KV cache spécifique"""
    # Écrire le fichier d'override systemd
    override = "[Service]\n"
    override += 'Environment="CUDA_VISIBLE_DEVICES=0"\n'
    override += f'Environment="OLLAMA_KV_CACHE_TYPE={kv_cache_type}"\n'
    if flash_attention:
        override += 'Environment="OLLAMA_FLASH_ATTENTION=1"\n'

    os.makedirs("/etc/systemd/system/ollama.service.d", exist_ok=True)
    with open("/etc/systemd/system/ollama.service.d/gpu.conf", "w") as f:
        f.write(override)

    subprocess.run(["systemctl", "daemon-reload"], capture_output=True)
    subprocess.run(["systemctl", "stop", "ollama"], capture_output=True)
    time.sleep(3)
    subprocess.run(["systemctl", "start", "ollama"], capture_output=True)
    time.sleep(3)

    # Vérifier qu'Ollama est prêt
    for _ in range(30):
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=5)
            if r.status_code == 200:
                return True
        except:
            pass
        time.sleep(1)
    return False

def run_request(prompt, num_predict=50):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": 32768,
            "num_predict": num_predict
        }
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
    keys = ["prompt_eval_count", "eval_count", "prefill_tps", "gen_tps", "ttft_s", "total_s"]
    med = {}
    for k in keys:
        values = [r[k] for r in results_list if k in r]
        if values:
            med[k] = round(statistics.median(values), 2)
    return med

def run_test_suite(label, prompt, prompt_label, num_predict=50):
    print(f"\n  {prompt_label}:")
    runs = []
    for run in range(1, RUNS + 1):
        print(f"    Run {run}/{RUNS}...", end=" ", flush=True)
        r = run_request(prompt, num_predict=num_predict)
        if "error" in r:
            print(f"ERREUR: {r['error']}")
            runs.append(r)
        else:
            print(f"prefill={r['prefill_tps']} t/s, gen={r['gen_tps']} t/s, total={r['total_s']}s")
            runs.append(r)

    valid = [r for r in runs if "error" not in r]
    if valid:
        med = median_metrics(valid)
        med["label"] = label
        med["prompt_label"] = prompt_label
        med["vram"] = get_vram().split('\n')[0]
        print(f"    MÉDIANE: prefill={med['prefill_tps']} t/s, gen={med['gen_tps']} t/s, VRAM: {med['vram']}")
        return med
    else:
        return {"label": label, "prompt_label": prompt_label, "error": "all failed"}

# ============================================================
# TESTS
# ============================================================
kv_configs = [
    ("f16", False, "KV cache f16 (défaut)"),
    ("q8_0", False, "KV cache q8_0"),
    ("q4_0", False, "KV cache q4_0"),
    ("f16", True, "KV cache f16 + Flash Attention"),
    ("q8_0", True, "KV cache q8_0 + Flash Attention"),
    ("q4_0", True, "KV cache q4_0 + Flash Attention"),
]

all_results = []

for kv_type, fa, label in kv_configs:
    print("\n" + "=" * 70)
    print(f"{label}")
    print(f"  OLLAMA_KV_CACHE_TYPE={kv_type}, OLLAMA_FLASH_ATTENTION={'1' if fa else '0'}")
    print("=" * 70)

    print("  Redémarrage d'Ollama...", end=" ", flush=True)
    if restart_ollama(kv_type, flash_attention=fa):
        print("OK")
    else:
        print("ÉCHEC")
        all_results.append({"label": label, "error": "ollama restart failed"})
        continue

    # Warmup
    print("  Warmup...", end=" ", flush=True)
    run_request("Hello", num_predict=5)
    print("OK")

    # Test prompt moyen
    r_med = run_test_suite(label, PROMPT_MEDIUM, "Prompt moyen (~500 tokens)")
    all_results.append(r_med)

    # Test grand prompt
    r_large = run_test_suite(label, PROMPT_LARGE, "Grand prompt (~8000 tokens)")
    all_results.append(r_large)

# Sauver
with open(f"{OUTDIR}/phase3_kvcache.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

# ============================================================
# RÉSUMÉ
# ============================================================
print("\n\n" + "=" * 70)
print("RÉSUMÉ KV CACHE + FLASH ATTENTION")
print("=" * 70)

print(f"\n{'Config':<40} | {'Prompt':<25} | {'Prefill t/s':>12} | {'Gen t/s':>10} | {'VRAM':>12}")
print("-" * 110)
for r in all_results:
    if "error" in r and isinstance(r.get("error"), str):
        print(f"{r.get('label','?'):<40} | {r.get('prompt_label','?'):<25} | {'ERREUR':>12} |")
    else:
        print(f"{r.get('label','?'):<40} | {r.get('prompt_label','?'):<25} | {r.get('prefill_tps','N/A'):>12} | {r.get('gen_tps','N/A'):>10} | {r.get('vram','N/A'):>12}")

# Restaurer la config par défaut
print("\nRestauration de la config par défaut...")
restart_ollama("", flash_attention=False)
# Réécrire le fichier d'override sans KV cache
with open("/etc/systemd/system/ollama.service.d/gpu.conf", "w") as f:
    f.write('[Service]\nEnvironment="CUDA_VISIBLE_DEVICES=0"\n')
subprocess.run(["systemctl", "daemon-reload"], capture_output=True)
subprocess.run(["systemctl", "restart", "ollama"], capture_output=True)
print("Config restaurée.")
