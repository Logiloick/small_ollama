#!/usr/bin/env python3
"""
Génère le rapport comparatif final pour Phase 6 spread.
Lit les JSON de résultats pour 2, 4, 8 GPU et compile le rapport.
Met aussi à jour RECAP_COMPLET.md.
"""

import json
import os
import statistics
from datetime import datetime

BASEDIR = "/root/small_ollama/H100/phase6_spread_results"

# Référence baseline 1 GPU
REF_1GPU = {
    "prefill_500": 2952,
    "prefill_max": 3120,
    "gen_50": 84.24,
}

# Résultats sans spread
REF_NO_SPREAD = {
    1: {"prefill_500": 2952, "gen_50": 84.19, "vram": "20 155 (GPU 0)"},
    2: {"prefill_500": 2954, "gen_50": 84.32, "vram": "20 158 (GPU 0 seul)"},
    4: {"prefill_500": 2971, "gen_50": 84.37, "vram": "20 164 (GPU 0 seul)"},
    8: {"prefill_500": 2952, "gen_50": 84.68, "vram": "20 178 (GPU 0 seul)"},
}

# Concurrence sans spread - 8 sessions
REF_NO_SPREAD_CONC8 = {
    1: {"gen_sess": "OOM", "throughput": "—", "vram": ">45 000", "status": "CRASH"},
    2: {"gen_sess": 21.7, "throughput": 173.5, "vram": "60 672", "status": "OK"},
    4: {"gen_sess": 23.0, "throughput": 184.2, "vram": "60 678", "status": "OK"},
    8: {"gen_sess": 22.5, "throughput": 179.7, "vram": "60 690", "status": "OK"},
}

# Phase 4 - concurrence 1 GPU
REF_1GPU_CONC = {
    1: {"gen_sess": 84.6, "throughput": 84.6, "vram": 20155},
    2: {"gen_sess": 43.3, "throughput": 86.6, "vram": 21839},
    4: {"gen_sess": 31.5, "throughput": 126.1, "vram": 28345},
    8: {"gen_sess": "OOM", "throughput": "—", "vram": ">45 000"},
}


def load_gpu_data(num_gpu):
    """Load summary data for a GPU config"""
    summary_path = f"{BASEDIR}/{num_gpu}gpu/summary.json"
    if not os.path.exists(summary_path):
        return None
    with open(summary_path) as f:
        return json.load(f)


def get_prefill_at_500(data):
    """Get prefill speed at ~500 tokens"""
    for r in data.get("baseline_prefill", []):
        if r.get("target_input_tokens") == 500 and "error" not in r:
            return r["prefill_tps"]
    return None


def get_gen_at_50(data):
    """Get gen speed at 50 tokens"""
    for r in data.get("baseline_generation", []):
        if r.get("target_output_tokens") == 50 and "error" not in r:
            return r["gen_tps"]
    return None


def get_conc_median(conc_data, level):
    """Get median metrics for a concurrency level"""
    runs = conc_data.get(str(level), [])
    if isinstance(runs, dict) or not runs:
        return None
    valid_runs = [r for r in runs if "error" not in r]
    if not valid_runs:
        return {"error": True}
    return {
        "gen_sess": round(statistics.median(r["avg_gen_per_session"] for r in valid_runs), 1),
        "throughput": round(statistics.median(r["total_throughput_gen"] for r in valid_runs), 1),
        "vram": max(r["vram_total_mib"] for r in valid_runs),
    }


# Load all data
gpu_data = {}
for n in [2, 4, 8]:
    d = load_gpu_data(n)
    if d:
        gpu_data[n] = d
        print(f"Loaded {n} GPU data")
    else:
        print(f"WARNING: No data for {n} GPU")

if not gpu_data:
    print("No data found! Run benchmarks first.")
    exit(1)

# ============================================================
# RAPPORT COMPARATIF
# ============================================================
lines = []
lines.append("# Phase 6 — Rapport comparatif : Multi-GPU avec OLLAMA_SCHED_SPREAD=true")
lines.append("")
lines.append(f"**Date** : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
lines.append(f"**Modèle** : granite4:small-h (19 Go)")
lines.append(f"**Serveur** : 8× NVIDIA L40S (45 Go VRAM chacune)")
lines.append(f"**Ollama** : v0.16.3 avec OLLAMA_SCHED_SPREAD=true")
lines.append("")
lines.append("---")
lines.append("")

# --- Mono-session ---
lines.append("## 1. Mono-session — Comparaison toutes configs")
lines.append("")
lines.append("### Prefill (~500 tokens input)")
lines.append("")
lines.append("| Config | Prefill (t/s) | Scaling vs 1 GPU | Gen (t/s) | Scaling vs 1 GPU |")
lines.append("|---|---|---|---|---|")

# 1 GPU ref
lines.append(f"| 1 GPU (ref) | {REF_1GPU['prefill_500']} | 1.00× | {REF_1GPU['gen_50']} | 1.00× |")

# Sans spread
for n in [2, 4, 8]:
    ns = REF_NO_SPREAD.get(n, {})
    p = ns.get("prefill_500", "?")
    g = ns.get("gen_50", "?")
    ps = f"{p/REF_1GPU['prefill_500']:.2f}×" if isinstance(p, (int, float)) else "?"
    gs = f"{g/REF_1GPU['gen_50']:.2f}×" if isinstance(g, (int, float)) else "?"
    lines.append(f"| {n} GPU sans spread | {p} | {ps} | {g} | {gs} |")

# Avec spread
for n in [2, 4, 8]:
    if n not in gpu_data:
        lines.append(f"| {n} GPU spread | — | — | — | — |")
        continue
    p = get_prefill_at_500(gpu_data[n])
    g = get_gen_at_50(gpu_data[n])
    ps = f"{p/REF_1GPU['prefill_500']:.2f}×" if p else "?"
    gs = f"{g/REF_1GPU['gen_50']:.2f}×" if g else "?"
    lines.append(f"| **{n} GPU spread** | **{p or '?'}** | **{ps}** | **{g or '?'}** | **{gs}** |")

lines.append("")

# Distribution VRAM
lines.append("### Distribution VRAM (après warmup)")
lines.append("")
lines.append("| Config | Distribution VRAM |")
lines.append("|---|---|")
lines.append("| 1 GPU | 20 155 MiB sur GPU 0 |")

for n in [2, 4, 8]:
    if n not in gpu_data:
        lines.append(f"| {n} GPU spread | — |")
        continue
    vd = gpu_data[n].get("vram_distribution", {})
    parts = [f"GPU{k}={v} MiB" for k, v in sorted(vd.items()) if int(k) < n]
    total = sum(v for k, v in vd.items() if int(k) < n)
    lines.append(f"| {n} GPU spread | {', '.join(parts)} (total={total} MiB) |")

lines.append("")

# Prefill ramp-up complet
lines.append("### Prefill ramp-up complet")
lines.append("")
header = "| Input tokens | 1 GPU (ref) |"
for n in [2, 4, 8]:
    if n in gpu_data:
        header += f" {n} GPU spread |"
lines.append(header)
sep = "|---|---|"
for n in [2, 4, 8]:
    if n in gpu_data:
        sep += "---|"
lines.append(sep)

ref_prefill = {
    100: 1591, 500: 2952, 1000: 2934, 2000: 3108,
    4000: 3098, 8000: 3137, 16000: 3120
}

for size in [100, 500, 1000, 2000, 4000, 8000, 16000]:
    row = f"| {size} | {ref_prefill.get(size, '?')} |"
    for n in [2, 4, 8]:
        if n in gpu_data:
            r = next((x for x in gpu_data[n].get("baseline_prefill", [])
                      if x.get("target_input_tokens") == size and "error" not in x), None)
            row += f" {r['prefill_tps'] if r else 'ERREUR'} |"
    lines.append(row)

lines.append("")

# Gen ramp-up
lines.append("### Génération ramp-up complet")
lines.append("")
header = "| Target tokens | 1 GPU (ref) |"
for n in [2, 4, 8]:
    if n in gpu_data:
        header += f" {n} GPU spread |"
lines.append(header)
sep = "|---|---|"
for n in [2, 4, 8]:
    if n in gpu_data:
        sep += "---|"
lines.append(sep)

ref_gen = {50: 84.36, 200: 83.08, 500: 82.85, 1000: 82.82, 2000: 82.77, 4000: 82.79}

for size in [50, 200, 500, 1000, 2000, 4000]:
    row = f"| {size} | {ref_gen.get(size, '?')} |"
    for n in [2, 4, 8]:
        if n in gpu_data:
            r = next((x for x in gpu_data[n].get("baseline_generation", [])
                      if x.get("target_output_tokens") == size and "error" not in x), None)
            row += f" {r['gen_tps'] if r else 'ERREUR'} |"
    lines.append(row)

lines.append("")
lines.append("---")
lines.append("")

# --- Concurrence ---
lines.append("## 2. Concurrence — Comparaison")
lines.append("")

for level in [1, 2, 4, 8, 16]:
    lines.append(f"### {level} session(s) simultanée(s)")
    lines.append("")
    lines.append("| Config | Gen/sess (t/s) | Throughput total (t/s) | VRAM (MiB) | Statut |")
    lines.append("|---|---|---|---|---|")

    # 1 GPU ref
    ref1 = REF_1GPU_CONC.get(level)
    if ref1:
        if ref1["gen_sess"] == "OOM":
            lines.append(f"| 1 GPU | OOM | — | {ref1['vram']} | CRASH |")
        else:
            lines.append(f"| 1 GPU | {ref1['gen_sess']} | {ref1['throughput']} | {ref1['vram']} | OK |")
    else:
        lines.append(f"| 1 GPU | — | — | — | non testé |")

    # Sans spread (8 sessions seulement dans les refs)
    if level == 8:
        for n in [2, 4, 8]:
            ns = REF_NO_SPREAD_CONC8.get(n, {})
            if ns.get("gen_sess") == "OOM":
                lines.append(f"| {n} GPU sans spread | OOM | — | {ns.get('vram', '?')} | CRASH |")
            elif ns:
                lines.append(f"| {n} GPU sans spread | {ns['gen_sess']} | {ns['throughput']} | {ns['vram']} | {ns['status']} |")

    # Avec spread
    for n in [2, 4, 8]:
        if n not in gpu_data:
            continue
        conc = gpu_data[n].get("concurrence", {})
        m = get_conc_median(conc, level)
        if m is None:
            lines.append(f"| **{n} GPU spread** | — | — | — | non testé |")
        elif "error" in m:
            lines.append(f"| **{n} GPU spread** | OOM/ERREUR | — | — | CRASH |")
        else:
            lines.append(f"| **{n} GPU spread** | **{m['gen_sess']}** | **{m['throughput']}** | **{m['vram']}** | **OK** |")

    lines.append("")

lines.append("---")
lines.append("")

# --- Scaling factor ---
lines.append("## 3. Scaling factor (perf N GPU / perf 1 GPU)")
lines.append("")
lines.append("### Mono-session")
lines.append("")
lines.append("| Config | Prefill scaling | Gen scaling |")
lines.append("|---|---|---|")
lines.append("| 1 GPU | 1.00× | 1.00× |")

for n in [2, 4, 8]:
    if n not in gpu_data:
        lines.append(f"| {n} GPU spread | — | — |")
        continue
    p = get_prefill_at_500(gpu_data[n])
    g = get_gen_at_50(gpu_data[n])
    ps = f"{p/REF_1GPU['prefill_500']:.2f}×" if p else "?"
    gs = f"{g/REF_1GPU['gen_50']:.2f}×" if g else "?"
    lines.append(f"| {n} GPU spread | {ps} | {gs} |")

lines.append("")

lines.append("### Throughput total en concurrence (8 sessions)")
lines.append("")
lines.append("| Config | Throughput (t/s) | Scaling vs 1 GPU mono |")
lines.append("|---|---|---|")
lines.append(f"| 1 GPU 1 sess | {REF_1GPU['gen_50']} | 1.00× |")

for n in [2, 4, 8]:
    if n not in gpu_data:
        continue
    conc = gpu_data[n].get("concurrence", {})
    m = get_conc_median(conc, 8)
    if m and "error" not in m:
        scaling = f"{m['throughput']/REF_1GPU['gen_50']:.2f}×"
        lines.append(f"| {n} GPU spread 8 sess | {m['throughput']} | {scaling} |")
    else:
        lines.append(f"| {n} GPU spread 8 sess | OOM/ERREUR | — |")

lines.append("")
lines.append("---")
lines.append("")

# --- Détail par session pour concurrence 8 sessions ---
lines.append("## 4. Détail par session — Concurrence 8 sessions")
lines.append("")
lines.append("Run médian pour chaque config GPU.")
lines.append("")

for n in [2, 4, 8]:
    if n not in gpu_data:
        continue
    conc = gpu_data[n].get("concurrence", {})
    runs = conc.get("8", [])
    if isinstance(runs, dict) or not runs:
        continue

    valid_runs = [r for r in runs if "error" not in r]
    if not valid_runs:
        lines.append(f"### {n} GPU spread — 8 sessions : ERREUR")
        lines.append("")
        continue

    # Pick median run
    sorted_runs = sorted(valid_runs, key=lambda r: r["total_throughput_gen"])
    median_run = sorted_runs[len(sorted_runs) // 2]

    lines.append(f"### {n} GPU spread — 8 sessions (run {median_run['run']})")
    lines.append("")
    lines.append("| Session | Prefill (t/s) | Gen (t/s) | Tokens gen | Total (s) | Wall (s) |")
    lines.append("|---|---|---|---|---|---|")
    for s in median_run.get("sessions", []):
        if "error" in s:
            lines.append(f"| {s['session_id']} | ERREUR | — | — | — | {s.get('wall_time_s', '?')} |")
        else:
            lines.append(f"| {s['session_id']} | {s['prefill_tps']} | {s['gen_tps']} | {s['eval_count']} | {s['total_s']} | {s['wall_time_s']} |")

    lines.append(f"")
    lines.append(f"Throughput total : gen={median_run['total_throughput_gen']} t/s")
    lines.append(f"VRAM total : {median_run['vram_total_mib']} MiB")
    if "vram_per_gpu" in median_run:
        vram_strs = [f"GPU{k}={v}" for k, v in sorted(median_run["vram_per_gpu"].items())]
        lines.append(f"VRAM détail : {', '.join(vram_strs)}")
    lines.append("")

lines.append("---")
lines.append("")

# --- Conclusions ---
lines.append("## 5. Conclusions")
lines.append("")
lines.append("*(À compléter après analyse des résultats)*")
lines.append("")

# Write report
report_path = "/root/small_ollama/H100/phase6_spread_comparatif.md"
with open(report_path, "w") as f:
    f.write("\n".join(lines))
print(f"Rapport comparatif sauvé : {report_path}")


# ============================================================
# MISE À JOUR RECAP_COMPLET.md
# ============================================================
recap_path = "/root/small_ollama/H100/RECAP_COMPLET.md"
with open(recap_path) as f:
    recap = f.read()

# Construire la section à ajouter/remplacer
spread_section = []
spread_section.append("## Multi-GPU AVEC OLLAMA_SCHED_SPREAD=true (Phase 6 spread)")
spread_section.append("")
spread_section.append(f"**Date** : {datetime.now().strftime('%Y-%m-%d')}")
spread_section.append("**Config** : OLLAMA_SCHED_SPREAD=true activé dans systemd.")
spread_section.append("")

# Mono-session
spread_section.append("### Mono-session")
spread_section.append("")
spread_section.append("| Config | Prefill (t/s) | Gen (t/s) | Scaling prefill | Scaling gen | VRAM |")
spread_section.append("|---|---|---|---|---|---|")
spread_section.append(f"| 1 GPU (ref) | {REF_1GPU['prefill_500']} | {REF_1GPU['gen_50']} | 1.00× | 1.00× | 20 155 MiB GPU0 |")

for n in [2, 4, 8]:
    if n not in gpu_data:
        continue
    p = get_prefill_at_500(gpu_data[n])
    g = get_gen_at_50(gpu_data[n])
    vd = gpu_data[n].get("vram_distribution", {})
    total_v = sum(v for k, v in vd.items() if int(k) < n)
    ps = f"{p/REF_1GPU['prefill_500']:.2f}×" if p else "?"
    gs = f"{g/REF_1GPU['gen_50']:.2f}×" if g else "?"
    spread_section.append(f"| {n} GPU spread | {p or '?'} | {g or '?'} | {ps} | {gs} | {total_v} MiB répartis |")

spread_section.append("")

# Concurrence
spread_section.append("### Concurrence")
spread_section.append("")
spread_section.append("| Config | Sessions | Gen/sess (t/s) | Throughput total (t/s) | VRAM (MiB) | Statut |")
spread_section.append("|---|---|---|---|---|---|")

for n in [2, 4, 8]:
    if n not in gpu_data:
        continue
    conc = gpu_data[n].get("concurrence", {})
    for level in [1, 2, 4, 8, 16]:
        m = get_conc_median(conc, level)
        if m is None:
            continue
        if "error" in m:
            spread_section.append(f"| {n} GPU spread | {level} | OOM | — | — | CRASH |")
        else:
            spread_section.append(f"| {n} GPU spread | {level} | {m['gen_sess']} | {m['throughput']} | {m['vram']} | OK |")

spread_section.append("")
spread_section.append("Détail complet par session : voir `phase6_spread_comparatif.md` et rapports individuels.")
spread_section.append("")

spread_text = "\n".join(spread_section)

# Replace or append
marker_start = "## À FAIRE : Multi-GPU AVEC OLLAMA_SCHED_SPREAD=true"
marker_alt = "## Multi-GPU AVEC OLLAMA_SCHED_SPREAD=true (Phase 6 spread)"

if marker_alt in recap:
    # Replace existing spread section
    idx_start = recap.index(marker_alt)
    # Find next ## section
    rest = recap[idx_start + len(marker_alt):]
    next_section = rest.find("\n## ")
    if next_section >= 0:
        idx_end = idx_start + len(marker_alt) + next_section
        recap = recap[:idx_start] + spread_text + "\n" + recap[idx_end:]
    else:
        # It's the last section before ---
        next_hr = rest.find("\n---")
        if next_hr >= 0:
            idx_end = idx_start + len(marker_alt) + next_hr
            recap = recap[:idx_start] + spread_text + recap[idx_end:]
        else:
            recap = recap[:idx_start] + spread_text
elif marker_start in recap:
    # Replace the "À FAIRE" section
    idx_start = recap.index(marker_start)
    rest = recap[idx_start + len(marker_start):]
    next_section = rest.find("\n## ")
    if next_section >= 0:
        idx_end = idx_start + len(marker_start) + next_section
        recap = recap[:idx_start] + spread_text + "\n" + recap[idx_end:]
    else:
        next_hr = rest.find("\n---")
        if next_hr >= 0:
            idx_end = idx_start + len(marker_start) + next_hr
            recap = recap[:idx_start] + spread_text + recap[idx_end:]
        else:
            recap = recap[:idx_start] + spread_text
else:
    # Append before "## Fichiers de données"
    marker_files = "## Fichiers de données"
    if marker_files in recap:
        idx = recap.index(marker_files)
        recap = recap[:idx] + spread_text + "\n---\n\n" + recap[idx:]
    else:
        recap += "\n\n---\n\n" + spread_text

with open(recap_path, "w") as f:
    f.write(recap)
print(f"RECAP_COMPLET.md mis à jour : {recap_path}")
