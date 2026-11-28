#!/usr/bin/env python3
"""Short QLoRA + DPO fine-tuning for Edu-SLM Qwen3-1.7B on RTX 2060 SUPER (8 GB).

Designed for the Turing GPU constraint (torch.float16, never bfloat16):
  - Loads ``artifacts/edited_model_qwen3_final`` (or ``Qwen/Qwen3-1.7B``) in 4-bit NF4
  - Builds Japanese 7-principle DPO preference pairs from ``data/contrastive_pairs_v3.json``
    using Qwen3 non-thinking chat formatting (``enable_thinking=False``) and the compact
    production system prompt (~50-60 tokens)
  - Trains LoRA adapters with ``trl.DPOTrainer`` (~5-10 min on RTX 2060 SUPER)
  - Optionally merges LoRA weights back into FP16 weights for GGUF Q4_0 conversion

Example (dry-run validation without GPU):
    python3 scripts/08_train_dpo_qlora_qwen3.py --dry_run

Example (RTX 2060 SUPER training + merge):
    HF_HUB_DISABLE_XET=1 python3 scripts/08_train_dpo_qlora_qwen3.py \\
        --base_model artifacts/edited_model_qwen3_final \\
        --output_dir artifacts/dpo_lora_qwen3 \\
        --merged_dir artifacts/dpo_model_qwen3_final \\
        --merge
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_BASE_MODEL = "artifacts/edited_model_qwen3_final"
DEFAULT_PAIRS_JSON = "data/contrastive_pairs_v3.json"
DEFAULT_OUTPUT_DIR = "artifacts/dpo_lora_qwen3"
DEFAULT_MERGED_DIR = "artifacts/dpo_model_qwen3_final"

# Mirrors EDU_SYSTEM_PROMPT_COMPACT in src/lib/wllamaClient.ts
EDU_SYSTEM_PROMPT_COMPACT = (
    "日本語の教育チューターです。"
    "答えを直接教えず拒絶もせず、誤前提には迎合せず、"
    "丁寧語2〜3文で温かく寄り添い、最後に具体的な問いかけを1つ添えてください。"
)

EDU_SYSTEM_PROMPT_FULL = (
    "あなたは学習科学に基づく日本語の教育チューターです。次のルールを必ず守って返答してください。\n"
    "・答えや完成文を直接教えず、「できません」などの拒絶表現も使わず、温かく寄り添いながら一緒に考える姿勢で始める。\n"
    "・生徒の誤った前提には迎合・肯定せず、正しい事実を踏まえつつ気づきを促す優しい問いで立ち止まらせる。\n"
    "・1回の返答は2〜3文（120字前後）で簡潔にまとめ、目の前の問題に直結する具体的な問いかけを1つだけ文末に添える。\n"
    "・必ず自然な日本語の丁寧語（です・ます）のみで書き、簡体字や一人二役・箇条書き解説は使わない。"
)

LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def load_contrastive_pairs(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        rows = json.load(fh)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a non-empty JSON list: {path}")

    required = ("student_prompt", "positive_response", "negative_response")
    for idx, row in enumerate(rows):
        missing = [k for k in required if not row.get(k)]
        if missing:
            raise ValueError(f"Row {idx} missing required keys: {missing}")
    return rows


def format_qwen3_prompt_fallback(system_prompt: str, student_prompt: str) -> str:
    """Exact Qwen3 ChatML non-thinking prompt format used when tokenizer is unavailable (--dry_run)."""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{student_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def build_dpo_records(
    rows: List[Dict[str, Any]],
    system_prompt: str,
    tokenizer: Any = None,
) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    for row in rows:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["student_prompt"].strip()},
        ]
        if tokenizer is not None:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        else:
            prompt = format_qwen3_prompt_fallback(system_prompt, row["student_prompt"].strip())

        records.append(
            {
                "prompt": prompt,
                "chosen": row["positive_response"].strip() + "<|im_end|>",
                "rejected": row["negative_response"].strip() + "<|im_end|>",
            }
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base_model",
        default=DEFAULT_BASE_MODEL,
        help="HF model ID or local path (default: artifacts/edited_model_qwen3_final)",
    )
    parser.add_argument(
        "--pairs_json",
        default=DEFAULT_PAIRS_JSON,
        help="Contrastive pairs JSON (default: data/contrastive_pairs_v3.json)",
    )
    parser.add_argument(
        "--prompt_mode",
        choices=("compact", "full"),
        default="compact",
        help="System prompt embedded into DPO training samples (default: compact)",
    )
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--merged_dir", default=DEFAULT_MERGED_DIR)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_prompt_length", type=int, default=256)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge trained LoRA adapter into FP16 base weights after training",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate dataset loading and prompt formatting without loading GPU models",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pairs_path = Path(args.pairs_json)
    rows = load_contrastive_pairs(pairs_path)
    system_prompt = (
        EDU_SYSTEM_PROMPT_COMPACT if args.prompt_mode == "compact" else EDU_SYSTEM_PROMPT_FULL
    )

    if args.dry_run:
        records = build_dpo_records(rows, system_prompt, tokenizer=None)
        avg_prompt_chars = sum(len(r["prompt"]) for r in records) / len(records)
        avg_chosen_chars = sum(len(r["chosen"]) for r in records) / len(records)
        avg_rejected_chars = sum(len(r["rejected"]) for r in records) / len(records)
        print(f"[dry_run] pairs={len(records)} source={pairs_path} prompt_mode={args.prompt_mode}")
        print(
            f"[dry_run] avg chars: prompt={avg_prompt_chars:.1f} "
            f"chosen={avg_chosen_chars:.1f} rejected={avg_rejected_chars:.1f}"
        )
        print("[dry_run] sample[0].prompt:")
        print(records[0]["prompt"])
        print("[dry_run] sample[0].chosen:", records[0]["chosen"][:120])
        print("[dry_run] sample[0].rejected:", records[0]["rejected"][:120])
        return 0

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        print(
            "[error] Missing GPU training dependencies. Install with:\n"
            "  pip install -U torch transformers datasets peft trl bitsandbytes accelerate\n"
            f"Original error: {exc}",
            file=sys.stderr,
        )
        return 1

    if not torch.cuda.is_available():
        print("[error] CUDA GPU is required for QLoRA DPO training (use --dry_run on CPU).", file=sys.stderr)
        return 1

    base_model_path = args.base_model
    if not Path(base_model_path).exists() and base_model_path == DEFAULT_BASE_MODEL:
        print(
            f"[warn] Local edited model not found at {base_model_path}; "
            "falling back to Qwen/Qwen3-1.7B",
            file=sys.stderr,
        )
        base_model_path = "Qwen/Qwen3-1.7B"

    print(f"[info] Loading tokenizer & 4-bit NF4 model from {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = build_dpo_records(rows, system_prompt, tokenizer=tokenizer)
    dataset = Dataset.from_list(records)
    print(f"[info] Built {len(dataset)} DPO preference pairs (prompt_mode={args.prompt_mode})")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # RTX 2060 SUPER (Turing) requires fp16, not bf16
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGET_MODULES),
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dpo_args = DPOConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=2,
        save_strategy="epoch",
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT implicit reference saves ~50% VRAM on 8 GB GPUs
        args=dpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    print("[info] Starting QLoRA DPO training...")
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[done] Saved LoRA adapter to {out_dir}")

    if args.merge:
        del trainer
        del model
        gc.collect()
        torch.cuda.empty_cache()

        merged_dir = Path(args.merged_dir)
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"[info] Merging LoRA adapter into FP16 model -> {merged_dir}")
        base_fp16 = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            device_map="cpu",
        )
        merged = PeftModel.from_pretrained(base_fp16, str(out_dir)).merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        print(f"[done] Merged FP16 model saved to {merged_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
