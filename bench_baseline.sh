#!/bin/bash
# Phase 2 — Benchmark baseline Granite 4.0 Small-H
# Usage: bash bench_baseline.sh

MODEL="granite4:small-h"
API="http://localhost:11434/api/generate"
NUM_CTX=4096
RUNS=3
OUTDIR="/root/benchmark-granite/phase2_results"
mkdir -p "$OUTDIR"

# Prompts standardisés
PROMPT_SHORT="Explain what a CPU cache is in 2-3 sentences."
PROMPT_MEDIUM="Explain the differences between TCP and UDP protocols. Cover their main characteristics, use cases, advantages and disadvantages, and provide concrete examples of applications that use each protocol."
PROMPT_LONG="Write a comprehensive tutorial on how to design and implement a REST API. Cover the following topics in detail: REST principles, HTTP methods, URL design, status codes, authentication methods, versioning strategies, error handling, rate limiting, pagination, and documentation best practices. Include code examples where relevant."

# Fonction pour extraire les métriques d'une réponse Ollama
extract_metrics() {
    local json_file="$1"
    local prompt_eval_count=$(python3 -c "import json; d=json.load(open('$json_file')); print(d.get('prompt_eval_count', 'N/A'))")
    local prompt_eval_duration=$(python3 -c "import json; d=json.load(open('$json_file')); print(d.get('prompt_eval_duration', 0))")
    local eval_count=$(python3 -c "import json; d=json.load(open('$json_file')); print(d.get('eval_count', 'N/A'))")
    local eval_duration=$(python3 -c "import json; d=json.load(open('$json_file')); print(d.get('eval_duration', 0))")
    local total_duration=$(python3 -c "import json; d=json.load(open('$json_file')); print(d.get('total_duration', 0))")
    local load_duration=$(python3 -c "import json; d=json.load(open('$json_file')); print(d.get('load_duration', 0))")

    # Calculs (durées en nanosecondes -> secondes)
    local prefill_speed=$(python3 -c "
pe_count = $prompt_eval_count
pe_dur = $prompt_eval_duration
if pe_dur > 0 and pe_count != 'N/A':
    print(f'{int(pe_count) / (pe_dur / 1e9):.2f}')
else:
    print('N/A')
")
    local gen_speed=$(python3 -c "
e_count = $eval_count
e_dur = $eval_duration
if e_dur > 0 and e_count != 'N/A':
    print(f'{int(e_count) / (e_dur / 1e9):.2f}')
else:
    print('N/A')
")
    local total_s=$(python3 -c "print(f'{$total_duration / 1e9:.3f}')")
    local load_s=$(python3 -c "print(f'{$load_duration / 1e9:.3f}')")
    local ttft_s=$(python3 -c "
ld = $load_duration
ped = $prompt_eval_duration
print(f'{(ld + ped) / 1e9:.3f}')
")

    echo "  Prompt tokens:      $prompt_eval_count"
    echo "  Generated tokens:   $eval_count"
    echo "  Prefill speed:      $prefill_speed tokens/s"
    echo "  Generation speed:   $gen_speed tokens/s"
    echo "  TTFT (load+prefill):$ttft_s s"
    echo "  Load duration:      $load_s s"
    echo "  Total duration:     $total_s s"
}

# Warmup — charger le modèle en mémoire
echo "=== WARMUP — Chargement du modèle en VRAM ==="
curl -s "$API" -d "{
  \"model\": \"$MODEL\",
  \"prompt\": \"Hello\",
  \"stream\": false,
  \"options\": { \"num_ctx\": $NUM_CTX }
}" > /dev/null
echo "Modèle chargé."
echo ""

# Snapshot VRAM après chargement
echo "=== VRAM après chargement du modèle ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo ""

# Boucle de tests
for PROMPT_TYPE in "short" "medium" "long"; do
    case $PROMPT_TYPE in
        short)  PROMPT="$PROMPT_SHORT" ;;
        medium) PROMPT="$PROMPT_MEDIUM" ;;
        long)   PROMPT="$PROMPT_LONG" ;;
    esac

    echo "========================================"
    echo "=== PROMPT: $PROMPT_TYPE (x$RUNS runs) ==="
    echo "========================================"

    for RUN in $(seq 1 $RUNS); do
        RESULT_FILE="$OUTDIR/${PROMPT_TYPE}_run${RUN}.json"
        echo ""
        echo "--- Run $RUN/$RUNS ($PROMPT_TYPE) ---"

        # Snapshot VRAM avant
        VRAM_BEFORE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')

        # Lancer la requête
        curl -s "$API" -d "{
          \"model\": \"$MODEL\",
          \"prompt\": $(python3 -c "import json; print(json.dumps('$PROMPT'))"),
          \"stream\": false,
          \"options\": { \"num_ctx\": $NUM_CTX }
        }" > "$RESULT_FILE"

        # Snapshot VRAM après
        VRAM_AFTER=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')

        echo "  VRAM GPU0: ${VRAM_BEFORE} -> ${VRAM_AFTER} MiB"
        extract_metrics "$RESULT_FILE"
    done
    echo ""
done

echo "=== VRAM finale ==="
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
echo ""
echo "=== Tous les résultats sauvés dans $OUTDIR ==="
