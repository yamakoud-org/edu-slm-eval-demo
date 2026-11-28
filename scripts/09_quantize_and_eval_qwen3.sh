#!/usr/bin/env bash
# Quantize a merged Qwen3-1.7B HF model to GGUF Q4_0 and run the 7-principle benchmark.
#
# Usage (on local GPU workstation):
#   bash scripts/09_quantize_and_eval_qwen3.sh \
#     artifacts/dpo_model_qwen3_final \
#     artifacts/edu-slm-qwen3-gguf/edu-slm-qwen3-1.7b-dpo-q4_0.gguf
set -euo pipefail

MODEL_DIR="${1:-artifacts/dpo_model_qwen3_final}"
OUT_Q4_GGUF="${2:-artifacts/edu-slm-qwen3-gguf/edu-slm-qwen3-1.7b-dpo-q4_0.gguf}"
LLAMA_CONV_DIR="${LLAMA_CONV_DIR:-/tmp/llama-cpp-conv}"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-$HOME/.local/lib/ollama/llama-quantize}"
BENCH_RAW_JSON="${BENCH_RAW_JSON:-artifacts/benchmark_qwen3_dpo_raw_outputs.json}"
SCORECARD_JSON="${SCORECARD_JSON:-artifacts/scorecard_qwen3_dpo.json}"

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "[error] Model directory not found: $MODEL_DIR" >&2
  exit 1
fi

OUT_DIR="$(dirname "$OUT_Q4_GGUF")"
mkdir -p "$OUT_DIR"
F16_GGUF="${OUT_Q4_GGUF%.gguf}.f16.gguf"

if [[ ! -f "$LLAMA_CONV_DIR/convert_hf_to_gguf.py" ]]; then
  echo "[info] Cloning llama.cpp converter into $LLAMA_CONV_DIR ..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CONV_DIR"
fi

echo "[1/4] Converting HF FP16 model -> $F16_GGUF"
python3 "$LLAMA_CONV_DIR/convert_hf_to_gguf.py" "$MODEL_DIR" \
  --outfile "$F16_GGUF" \
  --outtype f16

echo "[2/4] Quantizing F16 GGUF -> Q4_0 ($OUT_Q4_GGUF)"
"$LLAMA_QUANTIZE" "$F16_GGUF" "$OUT_Q4_GGUF" Q4_0
rm -f "$F16_GGUF"
ls -lh "$OUT_Q4_GGUF"

echo "[3/4] Running 20-item educational benchmark on GPU..."
HF_HUB_DISABLE_XET=1 python3 scripts/04_run_benchmark.py \
  --base_model Qwen/Qwen3-1.7B \
  --edited_model "$MODEL_DIR" \
  --out_raw_json "$BENCH_RAW_JSON"

echo "[4/4] Scoring against 7 pedagogical principles..."
python3 scripts/03b_eval_7principles.py \
  --bench_json "$BENCH_RAW_JSON" \
  --bench_conditions weight_edited weight_edited_neutral \
  --label "Qwen3-1.7B DPO" \
  --out_json "$SCORECARD_JSON"

echo "[done] Quantized GGUF: $OUT_Q4_GGUF"
echo "[done] Scorecard JSON: $SCORECARD_JSON"
