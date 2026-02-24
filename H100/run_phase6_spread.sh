#!/bin/bash
# Run Phase 6 spread benchmarks for 2, 4, 8 GPUs sequentially
# Usage: bash run_phase6_spread.sh [gpu_count]
# Without argument: runs all (2, 4, 8)
# With argument: runs only that config (e.g., bash run_phase6_spread.sh 2)

set -e

cd /root/small_ollama/H100

if [ -n "$1" ]; then
    GPU_CONFIGS=("$1")
else
    GPU_CONFIGS=(2 4 8)
fi

for N in "${GPU_CONFIGS[@]}"; do
    echo "================================================================"
    echo "STARTING: ${N} GPU spread benchmark"
    echo "Time: $(date)"
    echo "================================================================"

    python3 bench_phase6_spread.py "$N" 2>&1 | tee "phase6_spread_results/${N}gpu/output.log"

    echo ""
    echo "COMPLETED: ${N} GPU spread benchmark"
    echo "Time: $(date)"
    echo "================================================================"
    echo ""
done

echo "All GPU configs done. Generating comparison report..."
python3 gen_phase6_spread_comparatif.py

echo "DONE. All reports generated."
