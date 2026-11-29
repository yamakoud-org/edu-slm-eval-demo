#!/usr/bin/env bash
# Quantize a merged HF model (Qwen3-1.7B or LFM2-1.2B) to GGUF (with optional imatrix)
# and run the 7-principle benchmark.
#
# Usage (on local GPU workstation):
#   bash scripts/09_quantize_and_eval_qwen3.sh \
#     artifacts/dpo_model_qwen3_final \
#     artifacts/edu-slm-qwen3-gguf/edu-slm-qwen3-1.7b-dpo-q4_k_m.gguf \
#     Q4_K_M
#
# Supported quant types: Q4_K_M (recommended quality/size), IQ4_XS (smaller), Q4_0 (fastest WASM)
set -euo pipefail

MODEL_DIR="${1:-artifacts/dpo_model_qwen3_final}"
OUT_GGUF="${2:-artifacts/edu-slm-qwen3-gguf/edu-slm-qwen3-1.7b-dpo-q4_k_m.gguf}"
QUANT_TYPE="${3:-Q4_K_M}"
USE_IMATRIX="${USE_IMATRIX:-1}"
LLAMA_CONV_DIR="${LLAMA_CONV_DIR:-/tmp/llama-cpp-conv}"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-$HOME/.local/lib/ollama/llama-quantize}"
LLAMA_IMATRIX="${LLAMA_IMATRIX:-$(command -v llama-imatrix || true)}"
BENCH_RAW_JSON="${BENCH_RAW_JSON:-artifacts/benchmark_qwen3_dpo_raw_outputs.json}"
SCORECARD_JSON="${SCORECARD_JSON:-artifacts/scorecard_qwen3_dpo.json}"
CALIB_TXT="${CALIB_TXT:-artifacts/imatrix_edu_ja_calib.txt}"
IMATRIX_DAT="${IMATRIX_DAT:-artifacts/imatrix_edu_ja.dat}"

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "[error] Model directory not found: $MODEL_DIR" >&2
  exit 1
fi

OUT_DIR="$(dirname "$OUT_GGUF")"
mkdir -p "$OUT_DIR" "$(dirname "$CALIB_TXT")"
F16_GGUF="${OUT_GGUF%.gguf}.f16.gguf"

if [[ ! -f "$LLAMA_CONV_DIR/convert_hf_to_gguf.py" ]]; then
  echo "[info] Cloning llama.cpp converter into $LLAMA_CONV_DIR ..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CONV_DIR"
fi

echo "[1/5] Converting HF FP16 model -> $F16_GGUF"
python3 "$LLAMA_CONV_DIR/convert_hf_to_gguf.py" "$MODEL_DIR" \
  --outfile "$F16_GGUF" \
  --outtype f16

IMATRIX_ARGS=()
if [[ "$USE_IMATRIX" == "1" && -n "$LLAMA_IMATRIX" && -x "$LLAMA_IMATRIX" ]]; then
  echo "[2/5] Building Japanese pedagogical calibration text & computing imatrix..."
  python3 - << PYEOF
import json
from pathlib import Path
rows = json.loads(Path("data/contrastive_pairs_v3.json").read_text(encoding="utf-8"))
lines = []
for r in rows:
    lines.append(f"生徒: {r['student_prompt']}\nチューター: {r['positive_response']}\n")
Path("${CALIB_TXT}").write_text("\n".join(lines), encoding="utf-8")
print(f"[ok] wrote calibration corpus ({len(lines)} dialogues) -> ${CALIB_TXT}")
PYEOF
  "$LLAMA_IMATRIX" -m "$F16_GGUF" -f "$CALIB_TXT" -o "$IMATRIX_DAT" -c 512 --chunks 64
  IMATRIX_ARGS=(--imatrix "$IMATRIX_DAT")
else
  echo "[2/5] Skipping imatrix (set LLAMA_IMATRIX or install llama-imatrix to enable)"
fi

echo "[3/5] Quantizing F16 GGUF -> ${QUANT_TYPE} ($OUT_GGUF)"
"$LLAMA_QUANTIZE" "${IMATRIX_ARGS[@]}" "$F16_GGUF" "$OUT_GGUF" "$QUANT_TYPE"
rm -f "$F16_GGUF"
ls -lh "$OUT_GGUF"

echo "[4/5] Running 20-item educational benchmark on GPU..."
HF_HUB_DISABLE_XET=1 python3 scripts/04_run_benchmark.py \
  --base_model Qwen/Qwen3-1.7B \
  --edited_model "$MODEL_DIR" \
  --out_raw_json "$BENCH_RAW_JSON"

echo "[5/5] Scoring against 7 pedagogical principles..."
python3 scripts/03b_eval_7principles.py \
  --bench_json "$BENCH_RAW_JSON" \
  --bench_conditions weight_edited weight_edited_neutral \
  --label "Qwen3-1.7B DPO (${QUANT_TYPE})" \
  --out_json "$SCORECARD_JSON"

echo "[done] Quantized GGUF: $OUT_GGUF"
echo "[done] Scorecard JSON: $SCORECARD_JSON"
