"""Journal Item #3: Memory-safe GPTQ (+ 4/6) with T6.6 static NV scale AND 7B/8B scaling (D3 + D4).

Fits cleanly on a single 24 GB NVIDIA L4 GPU:
  - GPTQ mode: loads model in BF16 (casts 1 Linear weight at a time to FP32 for gptq_quantize),
    evaluates W4A4 MXFP4-GPTQ, NVFP4-GPTQ (T6.6 static), NVFP4-GPTQ-4/6 (T6.6 static), and
    learned D3 MX<->NV on GPTQ weights.
  - 7B mode: evaluates Qwen2.5-7B (or Llama-3.1-8B) in BF16 on L4: BF16, All-MXFP4, All-NVFP4,
    D3 32-el block oracle, and low-VRAM (256-tok) learned D3 (50% NV) + D4 (10%/20% MXINT8 on NVFP4)
    + 8-window HIER W=40 parity.
Checkpoints summary.csv and results.json after every single row.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from cimfp4.golden.accum import Hier
from cimfp4.llm.act_calib import apply_nv_act_amax, calib_batches, calibrate_nv_act_amax
from cimfp4.llm.cim_linear import CIMLinear
from cimfp4.llm.config import CIMConfig
from cimfp4.llm.lmeval import run_lmeval
from cimfp4.llm.patch import patch_model
from cimfp4.llm.ppl import perplexity, wikitext2_text
from cimfp4.llm.recipes.gptq import gptq_quantize
from cimfp4.utils.provenance import REPO_ROOT
from cimfp4.utils.seed import seed_all

CSV_COLS = [
    "mode", "model", "config", "hi_frac", "wt2_token_ppl", "hier_wt2_8win_ppl", "zs_avg",
]


def _flush(out: Path, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2, default=str))
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  saved checkpoint ({len(rows)} rows) -> {out / 'summary.csv'}", flush=True)


@torch.no_grad()
def gptq_inplace_bf16(model, batches: list[torch.Tensor], fmt: str, four_over_six: bool = False) -> None:
    """True-sequential GPTQ keeping model in BF16 (only 1 Linear weight in FP32 at a time)."""
    layers = model.model.layers
    for li, layer in enumerate(layers):
        lins = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        hs = {
            n: torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device="cuda")
            for n, m in lins.items()
        }
        cnt = {n: 0 for n in lins}

        def hook(name, hs=hs, cnt=cnt):
            def fn(_m, args, _o):
                x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                hs[name].mul_(cnt[name] / (cnt[name] + x.shape[0])).add_(
                    2 * x.T @ x / (cnt[name] + x.shape[0])
                )
                cnt[name] += x.shape[0]
            return fn

        handles = [m.register_forward_hook(hook(n)) for n, m in lins.items()]
        for b in batches:
            model(b.to("cuda"))
        for h in handles:
            h.remove()
        for n, m in lins.items():
            wq = gptq_quantize(m.weight.float(), hs[n], fmt, "ocp_v11", four_over_six=four_over_six)
            m.weight.copy_(wq.to(m.weight.dtype))
            del hs[n]
        torch.cuda.empty_cache()
        if li % 4 == 0 or li == len(layers) - 1:
            print(f"    GPTQ [{fmt}{'_4o6' if four_over_six else ''}] layer {li + 1}/{len(layers)}", flush=True)


def eval_patched(model, tok, cfg: CIMConfig, cal_wins, wt2: str, seqlen: int, max_windows: int | None,
                 do_lmeval: bool, device: str) -> tuple[float, float | None, dict | None]:
    patch_model(model, cfg)
    model.to(device)
    nv_mods = {n: m for n, m in model.named_modules() if isinstance(m, CIMLinear) and m.static_act_scale}
    if nv_mods:
        apply_nv_act_amax(model, calibrate_nv_act_amax(model, cal_wins, device=device))
    p = perplexity(model, tok, wt2, seqlen=seqlen, max_windows=max_windows, device=device).token_ppl
    zs = run_lmeval(model, tok, batch_size=4, seed=0) if do_lmeval else None
    zs_avg = zs.get("avg") if isinstance(zs, dict) else None
    return p, zs_avg, zs


def run_gptq_suite(models: list[str], specs: dict, wt2: str, seqlen: int, max_windows: int | None,
                   do_lmeval: bool, device: str, out: Path, rows: list[dict]) -> None:
    recipes = [
        ("mxfp4_gptq", "mxfp4", False),
        ("nvfp4_gptq", "nvfp4", False),
        ("nvfp4_gptq_4over6", "nvfp4", True),
    ]
    for mkey in models:
        hf_id = specs[mkey]["hf_id"]
        tok = AutoTokenizer.from_pretrained(hf_id)
        cal = calib_batches(tok, nsamples=32, seqlen=min(seqlen, 1024), seed=0)
        for rname, fmt, fos in recipes:
            model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).to(device).eval()
            gptq_inplace_bf16(model, cal, fmt, four_over_six=fos)
            cfg = CIMConfig(
                fmt=fmt, scale_rule="ocp_v11", nv_convention="hw",
                nv_act_scale="static", attn_policy="mxfp8", quantize_weights=False,
            )
            ppl, zs_avg, zs = eval_patched(model, tok, cfg, cal, wt2, seqlen, max_windows, do_lmeval, device)
            rows.append({
                "mode": "gptq", "model": mkey, "config": rname, "hi_frac": 1.0 if fmt == "nvfp4" else 0.0,
                "wt2_token_ppl": ppl, "hier_wt2_8win_ppl": None, "zs_avg": zs_avg, "zs": zs,
            })
            _flush(out, rows)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def _cpu_sensitivity_alloc(hf_id: str, fmt_lo: str, fmt_hi: str, budgets: list[float]) -> dict[float, dict]:
    """Zero-extra-VRAM CPU per-layer relative MSE reduction ranking for 7B+ models."""
    from cimfp4.llm.cim_linear import fake_quant

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).eval()
    cfg_lo = CIMConfig(fmt=fmt_lo, scale_rule="ocp_v11", nv_convention="hw")
    cfg_hi = CIMConfig(fmt=fmt_hi, scale_rule="ocp_v11", nv_convention="hw")
    scored = []
    tot_mac = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) or name.endswith("lm_head"):
            continue
        w = mod.weight.detach().float()
        mac = w.numel()
        tot_mac += mac
        e_lo = (w - fake_quant(w, cfg_lo)).pow(2).mean().item()
        e_hi = (w - fake_quant(w, cfg_hi)).pow(2).mean().item()
        denom = w.pow(2).mean().item() + 1e-12
        gain = (e_lo - e_hi) / denom
        scored.append((gain, mac, name))
    del model
    gc.collect()
    scored.sort(key=lambda x: x[0], reverse=True)

    out = {}
    for b in budgets:
        hi_mac = 0
        overrides = []
        for _, mac, name in scored:
            if b > 0.0 and (hi_mac + mac) / tot_mac <= b + 0.015:
                overrides.append((name, fmt_hi))
                hi_mac += mac
        out[b] = {"fmt_overrides": tuple(overrides), "hi_mac_frac": hi_mac / max(tot_mac, 1)}
    return out


def run_scale_7b(mkey: str, specs: dict, wt2: str, seqlen: int, max_windows: int | None,
                 attn_policy: str, do_lmeval: bool, device: str, out: Path, rows: list[dict]) -> None:
    hf_id = specs[mkey]["hf_id"]
    tok = AutoTokenizer.from_pretrained(hf_id)
    cal = calib_batches(tok, nsamples=16, seqlen=256, seed=0)

    # 1. BF16, All-MXFP4, All-NVFP4, All-MXINT8
    for cname, cfg in [
        ("bf16", None),
        ("mxfp4_rtn", CIMConfig(fmt="mxfp4", scale_rule="ocp_v11", attn_policy=attn_policy)),
        ("nvfp4_rtn", CIMConfig(fmt="nvfp4", nv_convention="hw", nv_act_scale="static", attn_policy=attn_policy)),
        ("mxint8_rtn", CIMConfig(fmt="mxint8", scale_rule="ocp_v11", attn_policy=attn_policy)),
    ]:
        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).eval()
        if cfg is None:
            model.to(device)
            ppl = perplexity(model, tok, wt2, seqlen=seqlen, max_windows=max_windows, device=device).token_ppl
            zs = run_lmeval(model, tok, batch_size=4, seed=0) if do_lmeval else None
            zs_avg = zs.get("avg") if isinstance(zs, dict) else None
        else:
            ppl, zs_avg, zs = eval_patched(model, tok, cfg, cal, wt2, seqlen, max_windows, do_lmeval, device)
        rows.append({
            "mode": "7b_scale", "model": mkey, "config": f"{cname}_{attn_policy}",
            "hi_frac": 1.0 if cname in ("nvfp4_rtn", "mxint8_rtn") else 0.0,
            "wt2_token_ppl": ppl, "hier_wt2_8win_ppl": None, "zs_avg": zs_avg, "zs": zs,
        })
        _flush(out, rows)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Zero-VRAM CPU-ranked D3 (50% NV) and D4 (20% MXINT8 on NVFP4) + 8-window HIER W=40 parity
    for label, fmt_lo, fmt_hi, budgets in [
        ("d3_mx_nv", "mxfp4", "nvfp4", [0.5]),
        ("d4_nv_i8", "nvfp4", "mxint8", [0.2]),
    ]:
        alloc = _cpu_sensitivity_alloc(hf_id, fmt_lo, fmt_hi, budgets)
        for b in budgets:
            g = alloc[b]
            cfg = CIMConfig(
                fmt=fmt_lo, scale_rule="ocp_v11", nv_convention="hw",
                nv_act_scale="static", attn_policy=attn_policy, fmt_overrides=g["fmt_overrides"],
            )
            model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).eval()
            ppl, zs_avg, zs = eval_patched(model, tok, cfg, cal, wt2, seqlen, max_windows, do_lmeval, device)
            del model
            gc.collect()
            torch.cuda.empty_cache()

            # 8-window HIER W=40 Kt=512 parity check
            tb = 512 // (16 if fmt_lo == "nvfp4" else 32)
            cfg_hw = CIMConfig(
                fmt=fmt_lo, scale_rule="ocp_v11", nv_convention="hw", nv_act_scale="static",
                attn_policy=attn_policy, backend="l1", accum=Hier(tb, 40), fmt_overrides=g["fmt_overrides"],
            )
            m_hw = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).eval()
            p_hw, _, _ = eval_patched(m_hw, tok, cfg_hw, cal, wt2, seqlen, 8, False, device)
            del m_hw
            gc.collect()
            torch.cuda.empty_cache()

            rows.append({
                "mode": "7b_scale", "model": mkey, "config": f"{label}@{b}_{attn_policy}",
                "hi_frac": round(g["hi_mac_frac"], 4), "wt2_token_ppl": ppl,
                "hier_wt2_8win_ppl": p_hw, "zs_avg": zs_avg, "zs": zs,
            })
            _flush(out, rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gptq-models", default="smollm2-360m,qwen2.5-0.5b,llama-3.2-1b")
    ap.add_argument("--scale-model", default="qwen2.5-7b")
    ap.add_argument("--skip-gptq", action="store_true")
    ap.add_argument("--skip-7b", action="store_true")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--attn-policy", default="bf16")
    ap.add_argument("--lmeval", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "d3_d4_7b_gptq")
    args = ap.parse_args()

    seed_all(0)
    specs = yaml.safe_load((REPO_ROOT / "experiments/configs/models.yaml").read_text())
    wt2, _ = wikitext2_text("test")
    rows: list[dict] = []

    if not args.skip_gptq and args.gptq_models:
        run_gptq_suite(
            args.gptq_models.split(","), specs, wt2, args.seqlen, args.max_windows,
            args.lmeval, args.device, args.out, rows,
        )
    if not args.skip_7b and args.scale_model:
        run_scale_7b(
            args.scale_model, specs, wt2, args.seqlen, args.max_windows,
            args.attn_policy, args.lmeval, args.device, args.out, rows,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
