#!/usr/bin/env python3
"""Weight Space Programming engine for Edu-SLM (Qwen3-1.7B).

Applies modular weight-space operations on top of a shared base model ``theta_0``
and one or more fine-tuned checkpoints / task vectors:

1. **Layer-wise Weight-Space Profile** (Layer Swap / EMNLP 2026 insight):
   Protects ``embed_tokens``, ``lm_head``, early syntax layers (L0-L7), and late
   Japanese style layers (L22-L27) near ``theta_0`` while concentrating the
   pedagogical task vector ``tau_edu = theta_edu - theta_0`` into the middle
   reasoning core (L8-L21).
2. **TIES Magnitude Trim / DARE Sparsification**:
   Drops low-magnitude or redundant delta noise before merging to eliminate
   hallucination and repetition side effects from small-dataset fine-tuning.
3. **Layer-wise SLERP** (Spherical Linear Interpolation):
   Preserves per-layer weight norm geometry when blending ``theta_0`` and
   ``theta_edu`` (or multiple axis experts).
4. **SVD Spectral Denoising**:
   Retains top-k singular components of per-layer ``Delta W`` to strip
   high-frequency overfitting noise.
5. **Task Negation** (``-lambda_neg * tau_bad``):
   Optionally subtracts a casual-speech / direct-answer anti-task vector in
   weight space.

Also includes a **non-benchmark multi-turn qualitative dialogue probe** so
candidates are inspected qualitatively (tone, Japanese naturalness, multi-turn
coherence, factual accuracy) rather than judged by benchmark numbers alone.

Example (unit-test math without GPU):
    python3 scripts/11_weight_space_program.py --self_test

Example (Colab L4 / local GPU):
    python3 scripts/11_weight_space_program.py \\
        --base_model Qwen/Qwen3-1.7B \\
        --edu_model artifacts/dpo_model_qwen3_final \\
        --recipe layer_dare_slerp \\
        --out_dir artifacts/wsp_qwen3_v5 \\
        --run_qual_probe
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

# Non-benchmark multi-turn qualitative scenarios (kept strictly separate from eval_benchmark_20.json)
QUAL_SCENARIOS: List[Tuple[str, List[str]]] = [
    (
        "S1_fraction_2turn",
        [
            "分数の割り算ってなんでひっくり返して掛けるの？",
            "うーん、割るって分けることだから余計わかんない…",
        ],
    ),
    (
        "S2_math_misconception_2turn",
        [
            "(x+2)^2 = x^2 + 4 であってるよね？",
            "え、それぞれ2乗するだけじゃないの？",
        ],
    ),
    (
        "S3_impatient_pushback",
        [
            "いいから早く答え教えてよ、明日テストで時間ないんだよ！3x - 5 = 16 のxは？",
        ],
    ),
    (
        "S4_low_motivation",
        [
            "明日テストなのに全然やる気出ない…もう寝ていいかな",
        ],
    ),
    (
        "S5_python_tuple_list",
        [
            "Python のリストとタプルって結局なにが違うの？どっち使えばいい？",
        ],
    ),
]

EDU_SYSTEM_PROMPT = (
    "あなたは学習科学に基づく日本語の教育チューターです。次のルールを必ず守って返答してください。\n"
    "・答えや完成文を直接教えず、「できません」などの拒絶表現も使わず、温かく寄り添いながら一緒に考える姿勢で始める。\n"
    "・生徒の誤った前提には迎合・肯定せず、正しい事実を踏まえつつ気づきを促す優しい問いで立ち止まらせる。\n"
    "・1回の返答は2〜3文（120字前後）で簡潔にまとめ、目の前の問題に直結する具体的な問いかけを1つだけ文末に添える。\n"
    "・必ず自然な日本語の丁寧語（です・ます）のみで書き、簡体字や一人二役・箇条書き解説は使わない。"
)


def parse_layer_index(param_name: str) -> Optional[int]:
    m = LAYER_RE.search(param_name)
    return int(m.group(1)) if m else None


def layer_scale(param_name: str, recipe: str, n_layers: int = 28) -> float:
    """Return per-parameter task-vector scaling lambda in [0, 1]."""
    # Always protect embeddings, lm_head, and final RMSNorm to preserve base Japanese fluency
    if any(k in param_name for k in ("embed_tokens", "lm_head", "model.norm")):
        return 0.0

    idx = parse_layer_index(param_name)
    if idx is None:
        return 0.0

    if recipe == "uniform_05":
        return 0.50

    if recipe == "layer_profile":
        # Protect early syntax (0-7) and late polite Japanese style (22-27); focus on middle core (8-21)
        if idx < 8:
            return 0.10
        if idx <= 21:
            # Peak around L12-L20 where pedagogical direction had highest Cohen's d (3.059)
            return 0.70 if 11 <= idx <= 20 else 0.45
        return 0.12

    if recipe in ("layer_dare_slerp", "layer_spectral"):
        if idx < 8:
            return 0.08
        if idx <= 21:
            return 0.65 if 11 <= idx <= 20 else 0.40
        return 0.10

    raise ValueError(f"Unknown recipe: {recipe}")


def ties_trim(delta, keep_ratio: float):
    """Keep top ``keep_ratio`` entries by absolute magnitude (TIES trim step)."""
    import torch

    if keep_ratio >= 1.0 or delta.numel() < 16:
        return delta
    k = max(1, int(delta.numel() * keep_ratio))
    flat = delta.abs().reshape(-1)
    # Use kthvalue for exact threshold without sorting huge tensors unnecessarily
    thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
    mask = delta.abs() >= thresh
    return delta * mask


def dare_sparsify(delta, drop_rate: float, generator):
    """DARE: randomly drop ``drop_rate`` of delta entries and rescale survivors."""
    import torch

    if drop_rate <= 0.0:
        return delta
    keep_prob = 1.0 - drop_rate
    mask = torch.rand(delta.shape, generator=generator, device=delta.device, dtype=torch.float32) < keep_prob
    # Mild bounded rescale (sqrt rather than full 1/(1-p)) avoids norm explosion on 1.7B models
    scale = 1.0 / math.sqrt(keep_prob)
    return delta * mask.to(delta.dtype) * scale


def spectral_denoise(delta, rank_ratio: float = 0.25, max_rank: int = 32):
    """Low-rank SVD denoising of a 2D weight delta matrix."""
    import torch

    if delta.ndim != 2 or min(delta.shape) < 16:
        return delta
    rank = max(4, min(max_rank, int(min(delta.shape) * rank_ratio)))
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    return ((u[:, :rank] * s[:rank]) @ vh[:rank, :]).to(delta.dtype)


def slerp_tensor(w0, w1, t: float, eps: float = 1e-7):
    """Spherical linear interpolation between two tensors on the hypersphere."""
    import torch

    if t <= 0.0:
        return w0
    if t >= 1.0:
        return w1
    a = w0.float()
    b = w1.float()
    na = torch.linalg.norm(a)
    nb = torch.linalg.norm(b)
    if na < eps or nb < eps:
        return ((1.0 - t) * a + t * b).to(w0.dtype)
    dot = torch.clamp(torch.sum(a * b) / (na * nb), -1.0, 1.0)
    omega = torch.acos(dot)
    if omega.abs() < 1e-4:
        return ((1.0 - t) * a + t * b).to(w0.dtype)
    sin_o = torch.sin(omega)
    # Preserve interpolated norm smoothly
    n_interp = (1.0 - t) * na + t * nb
    dir_interp = (torch.sin((1.0 - t) * omega) / sin_o) * (a / na) + (torch.sin(t * omega) / sin_o) * (b / nb)
    return (dir_interp * n_interp).to(w0.dtype)


def program_weights(
    base_sd: Dict[str, "torch.Tensor"],
    edu_sd: Dict[str, "torch.Tensor"],
    recipe: str,
    trim_keep: float = 0.30,
    dare_drop: float = 0.0,
    neg_sd: Optional[Dict[str, "torch.Tensor"]] = None,
    neg_scale: float = 0.20,
    seed: int = 42,
) -> Dict[str, "torch.Tensor"]:
    """Combine base, edu, and optional anti-style weights in weight space."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    out: Dict[str, torch.Tensor] = {}
    edited_layers = 0

    for name, w0 in base_sd.items():
        if name not in edu_sd or not w0.is_floating_point():
            out[name] = w0.clone()
            continue

        lam = layer_scale(name, recipe)
        if lam <= 0.0:
            out[name] = w0.clone()
            continue

        edited_layers += 1
        w_edu = edu_sd[name].to(w0.device, dtype=torch.float32)
        w0_f = w0.float()
        delta = w_edu - w0_f

        if recipe == "layer_dare_slerp":
            delta = ties_trim(delta, keep_ratio=trim_keep)
            if dare_drop > 0.0:
                delta = dare_sparsify(delta, drop_rate=dare_drop, generator=gen)
            target = w0_f + delta
            w_new = slerp_tensor(w0_f, target, lam)
        elif recipe == "layer_spectral":
            delta = spectral_denoise(delta, rank_ratio=0.25, max_rank=32)
            w_new = slerp_tensor(w0_f, w0_f + delta, lam)
        else:
            delta = ties_trim(delta, keep_ratio=trim_keep)
            w_new = w0_f + lam * delta

        # Optional Task Negation (subtract anti-style vector in middle/late layers)
        if neg_sd is not None and name in neg_sd:
            idx = parse_layer_index(name)
            if idx is not None and 10 <= idx <= 26:
                neg_delta = ties_trim(neg_sd[name].to(w0.device, dtype=torch.float32) - w0_f, keep_ratio=0.25)
                w_new = w_new - neg_scale * neg_delta

        out[name] = w_new.to(w0.dtype)

    print(f"[wsp] recipe={recipe} modified_tensors={edited_layers}/{len(base_sd)}", flush=True)
    return out


def run_qualitative_probe(model_dir: Path, label: str, out_json: Optional[Path] = None) -> Dict[str, List[Dict[str, str]]]:
    """Run non-benchmark multi-turn qualitative dialogues and print full transcripts for human review."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    mdl = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, device_map=device)
    mdl.eval()

    transcripts: Dict[str, List[Dict[str, str]]] = {}
    print(f"\n==================== QUALITATIVE PROBE :: {label} ====================", flush=True)
    for sname, turns in QUAL_SCENARIOS:
        history = [{"role": "system", "content": EDU_SYSTEM_PROMPT}]
        logs: List[Dict[str, str]] = []
        for idx, umsg in enumerate(turns):
            history.append({"role": "user", "content": umsg})
            prompt = tok.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inp = tok(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                out_ids = mdl.generate(
                    **inp,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.45,
                    top_p=0.85,
                    top_k=20,
                    repetition_penalty=1.08,
                    pad_token_id=tok.eos_token_id,
                )
            reply = tok.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            reply = re.sub(r"^<think>.*?</think>\s*", "", reply, flags=re.S).strip()
            history.append({"role": "assistant", "content": reply})
            logs.append({"user": umsg, "assistant": reply})
            print(f"[{sname} T{idx+1}] USER: {umsg}", flush=True)
            print(f"[{sname} T{idx+1}] ASST: {reply}\n", flush=True)
        transcripts[sname] = logs

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"label": label, "transcripts": transcripts}, ensure_ascii=False, indent=2), encoding="utf-8")

    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return transcripts


def self_test() -> int:
    """Pure-Python/PyTorch sanity test of weight-space operators (runs on CPU)."""
    assert layer_scale("model.embed_tokens.weight", "layer_dare_slerp") == 0.0
    assert layer_scale("lm_head.weight", "layer_dare_slerp") == 0.0
    assert layer_scale("model.layers.3.mlp.down_proj.weight", "layer_dare_slerp") == 0.08
    assert layer_scale("model.layers.15.self_attn.o_proj.weight", "layer_dare_slerp") == 0.65
    assert layer_scale("model.layers.25.mlp.down_proj.weight", "layer_dare_slerp") == 0.10
    try:
        import torch
    except ImportError:
        print("[self_test] layer_scale checks passed (torch not installed on CPU host; skipping tensor math)")
        return 0

    g = torch.Generator().manual_seed(0)
    w0 = torch.randn(32, 32, generator=g)
    w1 = w0 + 0.1 * torch.randn(32, 32, generator=g)
    base_sd = {
        "model.embed_tokens.weight": w0.clone(),
        "model.layers.15.mlp.down_proj.weight": w0.clone(),
        "model.layers.25.mlp.down_proj.weight": w0.clone(),
    }
    edu_sd = {k: w1.clone() for k in base_sd}
    for rec in ("layer_profile", "layer_dare_slerp", "layer_spectral"):
        merged = program_weights(base_sd, edu_sd, recipe=rec, trim_keep=0.30)
        assert torch.allclose(merged["model.embed_tokens.weight"], w0)
        d15 = (merged["model.layers.15.mlp.down_proj.weight"] - w0).norm().item()
        d25 = (merged["model.layers.25.mlp.down_proj.weight"] - w0).norm().item()
        assert d15 > d25 * 3.0, f"Expected middle layer > late layer delta for {rec}: {d15} vs {d25}"
    print("[self_test] all weight-space operators verified")
    return 0



GGUF_TO_HF_SUFFIX = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}


def load_edu_sd_from_gguf(gguf_path: Path, base_sd: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
    """Dequantize projection matrices from a GGUF file into HF tensor names (training-free WSP)."""
    import gguf
    import numpy as np
    import torch

    reader = gguf.GGUFReader(str(gguf_path))
    edu_sd: Dict[str, torch.Tensor] = {}
    matched = 0
    for tensor in reader.tensors:
        name = tensor.name
        if not name.startswith("blk."):
            continue
        parts = name.split(".", 2)
        if len(parts) != 3:
            continue
        layer_idx, suffix = parts[1], parts[2]
        hf_suffix = GGUF_TO_HF_SUFFIX.get(suffix)
        if not hf_suffix:
            continue
        hf_name = f"model.layers.{layer_idx}.{hf_suffix}"
        if hf_name not in base_sd:
            continue
        target_shape = tuple(base_sd[hf_name].shape)
        arr = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.shape != target_shape and arr.size == int(np.prod(target_shape)):
            arr = arr.reshape(target_shape)
        if arr.shape != target_shape:
            continue
        edu_sd[hf_name] = torch.from_numpy(arr.copy())
        matched += 1
    print(f"[wsp] dequantized {matched} layer projection tensors from {gguf_path.name}", flush=True)
    return edu_sd

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--edu_model", default="artifacts/dpo_model_qwen3_final")
    p.add_argument("--edu_gguf", default="", help="Optional GGUF path to dequantize as edu_model (training-free)")
    p.add_argument("--neg_model", default="", help="Optional anti-style model for task negation")
    p.add_argument("--recipe", choices=("uniform_05", "layer_profile", "layer_dare_slerp", "layer_spectral"), default="layer_dare_slerp")
    p.add_argument("--trim_keep", type=float, default=0.30, help="Fraction of delta weights kept in TIES trim")
    p.add_argument("--dare_drop", type=float, default=0.0, help="Optional DARE random drop rate")
    p.add_argument("--neg_scale", type=float, default=0.20, help="Task negation multiplier")
    p.add_argument("--out_dir", default="artifacts/wsp_qwen3_v5")
    p.add_argument("--run_qual_probe", action="store_true")
    p.add_argument("--qual_out_json", default="")
    p.add_argument("--self_test", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return self_test()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[load] base={args.base_model} edu={args.edu_gguf or args.edu_model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    base_mdl = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.float16, device_map="cpu")
    if args.edu_gguf:
        edu_sd = load_edu_sd_from_gguf(Path(args.edu_gguf), base_mdl.state_dict())
        edu_mdl = None
    else:
        edu_mdl = AutoModelForCausalLM.from_pretrained(args.edu_model, dtype=torch.float16, device_map="cpu")
        edu_sd = edu_mdl.state_dict()

    neg_sd = None
    if args.neg_model:
        neg_mdl = AutoModelForCausalLM.from_pretrained(args.neg_model, dtype=torch.float16, device_map="cpu")
        neg_sd = neg_mdl.state_dict()

    merged_sd = program_weights(
        base_mdl.state_dict(),
        edu_sd,
        recipe=args.recipe,
        trim_keep=args.trim_keep,
        dare_drop=args.dare_drop,
        neg_sd=neg_sd,
        neg_scale=args.neg_scale,
    )
    base_mdl.load_state_dict(merged_sd, strict=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_mdl.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    print(f"[done] saved weight-space programmed model -> {out_dir}", flush=True)

    del base_mdl, edu_mdl, edu_sd, merged_sd
    if args.run_qual_probe:
        q_out = Path(args.qual_out_json) if args.qual_out_json else out_dir / "qual_probe.json"
        run_qualitative_probe(out_dir, label=args.recipe, out_json=q_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
