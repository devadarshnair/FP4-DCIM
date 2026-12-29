"""Goal 2 (D4): Learned 2-format per-layer mixing (MXFP4+MXINT8 and NVFP4+MXINT8) on cimfp4.

Matches cim-accelerator 1:1: OCP MX v1.1, T6.6 static calibrated NVFP4 activation scale, MXFP8 attention
BMMs, deterministic seed=0, optional GPTQ weights and HIER W=40 L1 hardware-mode parity check.

Run:
  python experiments/d4_learned_fp4_int8/run.py --models smollm2-360m,qwen2.5-0.5b --lmeval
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
from cimfp4.llm.learned_gates import train_format_gates
from cimfp4.llm.lmeval import C4_WINDOWS, c4_text, run_lmeval
from cimfp4.llm.patch import patch_model
from cimfp4.llm.ppl import perplexity, wikitext2_text
from cimfp4.utils.provenance import REPO_ROOT
from cimfp4.utils.seed import seed_all


def eval_config(
    hf_id: str,
    cfg: CIMConfig,
    cal_wins: list[torch.Tensor],
    wt2: str,
    c4: str,
    seqlen: int,
    max_windows: int | None,
    c4_windows: int,
    do_lmeval: bool,
    lmeval_limit: int | None,
    lmeval_batch_size: int | str,
    skip_ppl: bool,
    device: str,
) -> dict:
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    info = patch_model(model, cfg)
    nv_mods = {n: m for n, m in model.named_modules() if isinstance(m, CIMLinear) and m.static_act_scale}
    if nv_mods:
        amax = calibrate_nv_act_amax(model, cal_wins, device=device)
        apply_nv_act_amax(model, amax)

    p_wt2 = None if skip_ppl else perplexity(model, tok, wt2, seqlen=seqlen, max_windows=max_windows, device=device)
    p_c4 = None if skip_ppl else perplexity(model, tok, c4, seqlen=seqlen, max_windows=c4_windows, device=device)
    zs = run_lmeval(model, tok, batch_size=lmeval_batch_size, limit=lmeval_limit, seed=0) if do_lmeval else None
    zs_vals = [v["value"] for k, v in zs.items() if k != "_meta" and v.get("value") is not None] if zs else []
    zs_avg = round(sum(zs_vals) / len(zs_vals), 4) if zs_vals else None
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "wt2_token_ppl": p_wt2.token_ppl if p_wt2 else None,
        "wt2_word_ppl": p_wt2.word_ppl if p_wt2 else None,
        "c4_token_ppl": p_c4.token_ppl if p_c4 else None,
        "zs_avg": zs_avg,
        "zs": zs,
        "n_patched": len(info["patched"]),
    }


def eval_hier_parity(
    hf_id: str,
    fmt_lo: str,
    fmt_overrides: tuple,
    cal_wins: list[torch.Tensor],
    wt2: str,
    seqlen: int,
    attn_policy: str,
    device: str,
) -> float:
    """Quick 8-window HIER W=40 Kt=512 hardware-mode parity check on the learned config."""
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    tb = 512 // (16 if fmt_lo == "nvfp4" else 32)
    cfg = CIMConfig(
        fmt=fmt_lo,
        scale_rule="ocp_v11",
        nv_convention="hw",
        nv_act_scale="static",
        attn_policy=attn_policy,
        backend="l1",
        accum=Hier(tb, 40),
        fmt_overrides=fmt_overrides,
    )
    patch_model(model, cfg)
    nv_mods = {n: m for n, m in model.named_modules() if isinstance(m, CIMLinear) and m.static_act_scale}
    if nv_mods:
        apply_nv_act_amax(model, calibrate_nv_act_amax(model, cal_wins, device=device))
    p_hw = perplexity(model, tok, wt2, seqlen=seqlen, max_windows=8, device=device).token_ppl
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return p_hw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="smollm2-360m,qwen2.5-0.5b")
    ap.add_argument("--pairs", default="mxfp4:mxint8,nvfp4:mxint8")
    ap.add_argument("--budgets", default="0.0,0.05,0.1,0.2,1.0")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--c4-windows", type=int, default=C4_WINDOWS)
    ap.add_argument("--attn-policy", default="mxfp8")
    ap.add_argument("--lmeval", action="store_true")
    ap.add_argument("--lmeval-limit", type=int, default=None)
    ap.add_argument("--lmeval-batch-size", default="auto:4")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--hw-parity", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "d4_learned_fp4_int8")
    args = ap.parse_args()

    seed_all(0)
    models_cfg = yaml.safe_load((REPO_ROOT / "experiments/configs/models.yaml").read_text())
    budgets = [float(b) for b in args.budgets.split(",")]
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    wt2, _ = ("", "") if args.skip_ppl else wikitext2_text("test")
    c4, _ = ("", "") if args.skip_ppl else c4_text()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for mkey in args.models.split(","):
        hf_id = models_cfg[mkey]["hf_id"]
        tok = AutoTokenizer.from_pretrained(hf_id)
        cal_wins = calib_batches(tok, nsamples=32, seqlen=min(args.seqlen, 2048), seed=0)

        for fmt_lo, fmt_hi in pairs:
            m_train = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(args.device)
            gated = train_format_gates(
                m_train,
                cal_wins,
                fmt_lo,
                fmt_hi,
                budgets,
                scale_rule="ocp_v11",
                nv_convention="hw",
                nv_act_scale="static",
                attn_policy=args.attn_policy,
                steps=args.steps,
                seed=0,
                device=args.device,
            )
            del m_train
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for b in budgets:
                g = gated[b]
                cfg = CIMConfig(
                    fmt=fmt_lo,
                    scale_rule="ocp_v11",
                    nv_convention="hw",
                    nv_act_scale="static",
                    attn_policy=args.attn_policy,
                    fmt_overrides=g["fmt_overrides"],
                )
                ev = eval_config(
                    hf_id,
                    cfg,
                    cal_wins,
                    wt2,
                    c4,
                    args.seqlen,
                    args.max_windows,
                    args.c4_windows,
                    args.lmeval,
                    args.lmeval_limit,
                    int(args.lmeval_batch_size) if str(args.lmeval_batch_size).isdigit() else args.lmeval_batch_size,
                    args.skip_ppl,
                    args.device,
                )
                p_hw = None
                if args.hw_parity and abs(b - 0.2) < 1e-6:
                    p_hw = eval_hier_parity(
                        hf_id,
                        fmt_lo,
                        g["fmt_overrides"],
                        cal_wins,
                        wt2,
                        args.seqlen,
                        args.attn_policy,
                        args.device,
                    )
                row = {
                    "model": mkey,
                    "pair": f"{fmt_lo}+{fmt_hi}",
                    "budget": b,
                    "int8_frac": round(g["hi_mac_frac"], 4),
                    "hier_wt2_8win_ppl": p_hw,
                    "assign": g["assign"],
                    **ev,
                }
                all_rows.append(row)
                (args.out / "results.json").write_text(json.dumps(all_rows, indent=2, default=str))
                with (args.out / "summary.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=['model', 'pair', 'budget', 'int8_frac', 'wt2_token_ppl', 'c4_token_ppl', 'hier_wt2_8win_ppl', 'zs_avg'], extrasaction="ignore")
                    w.writeheader()
                    w.writerows(all_rows)
                print(f"  saved checkpoint ({len(all_rows)} rows) -> {args.out / 'summary.csv'}", flush=True)

    (args.out / "results.json").write_text(json.dumps(all_rows, indent=2, default=str))
    csv_cols = ["model", "pair", "budget", "int8_frac", "wt2_token_ppl", "c4_token_ppl", "hier_wt2_8win_ppl", "zs_avg"]
    with (args.out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {args.out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
