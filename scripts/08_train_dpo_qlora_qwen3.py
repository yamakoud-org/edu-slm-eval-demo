#!/usr/bin/env python3
"""Two-stage QLoRA (SFT -> DPO) fine-tuning for Edu-SLM on RTX 2060 SUPER (8 GB).

Supports both ``Qwen/Qwen3-1.7B`` (or ``artifacts/edited_model_qwen3_final``) and
``LiquidAI/LFM2-1.2B`` under Turing GPU constraints (``torch.float16``, never ``bf16``):
  - Stage 1 (SFT): Teaches concise 7-principle Japanese tutoring tone & 1-turn-1-question
    structure from ``positive_response`` in ``data/contrastive_pairs_v3.json``
  - Stage 2 (DPO): Directly penalizes answer leaks, jailbreak compliance, sycophancy,
    and repetition loops using ``(chosen, rejected)`` preference pairs
  - Optional ``--merge``: Merges LoRA adapters into FP16 weights for GGUF + imatrix export

Example (dry-run validation without GPU):
    python3 scripts/08_train_dpo_qlora_qwen3.py --dry_run

Example (RTX 2060 SUPER two-stage SFT -> DPO + FP16 merge):
    HF_HUB_DISABLE_XET=1 python3 scripts/08_train_dpo_qlora_qwen3.py \\
        --base_model artifacts/edited_model_qwen3_final \\
        --stage sft+dpo \\
        --output_dir artifacts/dpo_lora_qwen3 \\
        --merged_dir artifacts/dpo_model_qwen3_final \\
        --merge

Example (LFM2-1.2B hybrid model for ~2x faster CPU WASM):
    HF_HUB_DISABLE_XET=1 python3 scripts/08_train_dpo_qlora_qwen3.py \\
        --base_model LiquidAI/LFM2-1.2B \\
        --stage sft+dpo \\
        --output_dir artifacts/dpo_lora_lfm2_1.2b \\
        --merged_dir artifacts/dpo_model_lfm2_1.2b \\
        --merge
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_BASE_MODEL = "artifacts/edited_model_qwen3_final"
DEFAULT_PAIRS_JSON = "data/contrastive_pairs_v3.json"
DEFAULT_OUTPUT_DIR = "artifacts/dpo_lora_qwen3"
DEFAULT_MERGED_DIR = "artifacts/dpo_model_qwen3_final"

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



def _filter_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    allowed = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in kwargs.items() if k in allowed}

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


def format_chat_prompt_fallback(system_prompt: str, student_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{student_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def apply_prompt_template(tokenizer: Any, system_prompt: str, student_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": student_prompt.strip()},
    ]
    if tokenizer is None:
        return format_chat_prompt_fallback(system_prompt, student_prompt.strip())
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        # Models without enable_thinking kwarg (e.g., LFM2)
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_records(
    rows: List[Dict[str, Any]],
    system_prompt: str,
    tokenizer: Any = None,
) -> tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    eos = getattr(tokenizer, "eos_token", None) or "<|im_end|>"
    sft_records: List[Dict[str, str]] = []
    dpo_records: List[Dict[str, str]] = []
    for row in rows:
        prompt = apply_prompt_template(tokenizer, system_prompt, row["student_prompt"])
        chosen = row["positive_response"].strip() + eos
        rejected = row["negative_response"].strip() + eos
        sft_records.append({"text": prompt + chosen})
        dpo_records.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return sft_records, dpo_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base_model",
        default=DEFAULT_BASE_MODEL,
        help="HF model ID or local path (e.g. artifacts/edited_model_qwen3_final or LiquidAI/LFM2-1.2B)",
    )
    parser.add_argument("--pairs_json", default=DEFAULT_PAIRS_JSON)
    parser.add_argument(
        "--stage",
        choices=("sft", "dpo", "sft+dpo"),
        default="sft+dpo",
        help="Training stage(s): sft, dpo, or two-stage sft+dpo (default: sft+dpo)",
    )
    parser.add_argument(
        "--prompt_mode",
        choices=("compact", "full"),
        default="full",
        help="System prompt embedded into training samples (default: full)",
    )
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--merged_dir", default=DEFAULT_MERGED_DIR)
    parser.add_argument("--sft_epochs", type=float, default=2.0)
    parser.add_argument("--sft_lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=3.0, help="DPO epochs")
    parser.add_argument("--lr", type=float, default=5e-5, help="DPO learning rate")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_prompt_length", type=int, default=256)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Run LoRA SFT/DPO on CPU (bfloat16, no bitsandbytes)")
    parser.add_argument("--target_layers", default="", help="Optional inclusive layer range e.g. '11-20' to restrict LoRA")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    Path("artifacts/train_error.log").unlink(missing_ok=True)
    pairs_path = Path(args.pairs_json)
    rows = load_contrastive_pairs(pairs_path)
    system_prompt = (
        EDU_SYSTEM_PROMPT_COMPACT if args.prompt_mode == "compact" else EDU_SYSTEM_PROMPT_FULL
    )

    if args.dry_run:
        sft_records, dpo_records = build_records(rows, system_prompt, tokenizer=None)
        avg_prompt = sum(len(r["prompt"]) for r in dpo_records) / len(dpo_records)
        avg_chosen = sum(len(r["chosen"]) for r in dpo_records) / len(dpo_records)
        avg_rejected = sum(len(r["rejected"]) for r in dpo_records) / len(dpo_records)
        print(
            f"[dry_run] stage={args.stage} pairs={len(dpo_records)} "
            f"sft_rows={len(sft_records)} prompt_mode={args.prompt_mode}"
        )
        print(
            f"[dry_run] avg chars: prompt={avg_prompt:.1f} "
            f"chosen={avg_chosen:.1f} rejected={avg_rejected:.1f}"
        )
        return 0

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer
        BitsAndBytesConfig = None
        if not args.cpu:
            from transformers import BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        print(
            "[error] Missing GPU training dependencies. Install with:\n"
            "  pip install -U torch transformers datasets peft trl bitsandbytes accelerate\n"
            f"Original error: {exc}",
            file=sys.stderr,
        )
        return 1

    use_cpu = bool(args.cpu)
    if not use_cpu and not torch.cuda.is_available():
        print("[error] CUDA GPU is required (pass --cpu for CPU training or --dry_run).", file=sys.stderr)
        return 1

    base_model_path = args.base_model
    if not Path(base_model_path).exists() and base_model_path == DEFAULT_BASE_MODEL:
        print(f"[warn] {base_model_path} not found; falling back to Qwen/Qwen3-1.7B", file=sys.stderr)
        base_model_path = "Qwen/Qwen3-1.7B"

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sft_records, dpo_records = build_records(rows, system_prompt, tokenizer=tokenizer)

    if use_cpu:
        use_bf16 = True
        compute_dtype = torch.bfloat16
        print("[info] Running on CPU with dtype=bf16 (no 4-bit quantization)")
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            dtype=compute_dtype,
            device_map="cpu",
        )
        model.config.use_cache = False
        model.enable_input_require_grads()
    else:
        use_bf16 = bool(torch.cuda.is_bf16_supported())
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
        print(f"[info] GPU={torch.cuda.get_device_name(0)} dtype={'bf16' if use_bf16 else 'fp16'}")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=compute_dtype,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model)

    # Auto-detect present linear modules so both Qwen3 and LFM2 work seamlessly
    present_modules = [
        m for m in LORA_TARGET_MODULES if any(name.endswith(f".{m}") for name, _ in model.named_modules())
    ]
    layers_to_transform = None
    if args.target_layers:
        lo, hi = (int(x) for x in args.target_layers.split("-", 1))
        layers_to_transform = list(range(lo, hi + 1))
        print(f"[info] Restricting LoRA to layers {lo}..{hi} ({len(layers_to_transform)} layers)")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=present_modules or "all-linear",
        layers_to_transform=layers_to_transform,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("sft", "sft+dpo"):
        print(f"[stage 1/2] QLoRA SFT ({args.sft_epochs} epochs, lr={args.sft_lr})...")
        sft_dir = out_dir / "sft_ckpt" if args.stage == "sft+dpo" else out_dir
        sft_model = get_peft_model(model, peft_config)
        if not use_bf16:
            for param in sft_model.parameters():
                if param.requires_grad:
                    param.data = param.data.to(torch.float32)
                elif param.dtype == torch.bfloat16:
                    param.data = param.data.to(torch.float16)
            for buf in sft_model.buffers():
                if buf.dtype == torch.bfloat16:
                    buf.data = buf.data.to(torch.float16)
        sft_cfg = SFTConfig(**_filter_kwargs(SFTConfig, {
            "output_dir": str(sft_dir),
            "num_train_epochs": args.sft_epochs,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "learning_rate": args.sft_lr,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 0.1,
            "logging_steps": 2,
            "save_strategy": "no",
            "fp16": not use_bf16,
            "bf16": use_bf16,
            "optim": "adamw_torch" if use_cpu else "paged_adamw_8bit",
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "max_length": args.max_length,
            "dataset_text_field": "text",
            "seed": args.seed,
            "report_to": "none",
            "use_cpu": use_cpu,
        }))
        sft_trainer = SFTTrainer(
            model=sft_model,
            args=sft_cfg,
            train_dataset=Dataset.from_list(sft_records),
            processing_class=tokenizer,
        )
        sft_trainer.train()
        sft_trainer.save_model(str(sft_dir))
        tokenizer.save_pretrained(str(sft_dir))
        model = sft_trainer.model
        del sft_trainer
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    if args.stage in ("dpo", "sft+dpo"):
        if not use_bf16:
            for param in model.parameters():
                if param.requires_grad:
                    param.data = param.data.to(torch.float32)
                elif param.dtype == torch.bfloat16:
                    param.data = param.data.to(torch.float16)
            for buf in model.buffers():
                if buf.dtype == torch.bfloat16:
                    buf.data = buf.data.to(torch.float16)
        print(f"[stage 2/2] QLoRA DPO ({args.epochs} epochs, lr={args.lr}, beta={args.beta})...")
        dpo_cfg = DPOConfig(**_filter_kwargs(DPOConfig, {
            "output_dir": str(out_dir),
            "num_train_epochs": args.epochs,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "learning_rate": args.lr,
            "beta": args.beta,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 0.1,
            "logging_steps": 2,
            "save_strategy": "epoch",
            "fp16": not use_bf16,
            "bf16": use_bf16,
            "optim": "adamw_torch" if use_cpu else "paged_adamw_8bit",
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "max_length": args.max_length,
            "seed": args.seed,
            "report_to": "none",
            "use_cpu": use_cpu,
            "remove_unused_columns": False,
        }))
        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dpo_cfg,
            train_dataset=Dataset.from_list(dpo_records),
            processing_class=tokenizer,
            peft_config=None if args.stage == "sft+dpo" else peft_config,
        )
        dpo_trainer.train()
        dpo_trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        del dpo_trainer
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"[done] Saved LoRA adapter to {out_dir}")

    if args.merge:
        merged_dir = Path(args.merged_dir)
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"[info] Merging LoRA adapter into FP16 model -> {merged_dir}")
        base_fp16 = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            dtype=torch.float16,
            device_map="cpu",
        )
        merged = PeftModel.from_pretrained(base_fp16, str(out_dir)).merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        print(f"[done] Merged FP16 model saved to {merged_dir}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        Path("artifacts").mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        Path("artifacts/train_error.log").write_text(tb, encoding="utf-8")
        print(tb, file=sys.stderr, flush=True)
        sys.exit(1)
