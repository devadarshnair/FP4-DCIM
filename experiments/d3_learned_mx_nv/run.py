"""Goal 1 (D3): Learned per-layer MXFP4 <-> NVFP4 selection on partner's exact v2 (NV_GATE=1) hardware.

Matches cim-accelerator 1:1: OCP v1.1 MXFP4, T6.6 static calibrated NVFP4 activation scale, MXFP8 attention
BMMs, deterministic seed=0, TF32 off.

Run:
  python experiments/d3_learned_mx_nv/run.py --models smollm2-360m,qwen2.5-0.5b --lmeval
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

from cimfp4.llm.act_calib import apply_nv_act_amax, calib_batches, calibrate_nv_act_amax
from cimfp4.llm.cim_linear import CIMLinear
from cimfp4.llm.config import CIMConfig
from cimfp4.llm.learned_gates import train_format_gates
from cimfp4.llm.lmeval import C4_WINDOWS, c4_text, run_lmeval
from cimfp4.llm.patch import patch_model
from cimfp4.llm.ppl import perplexity, wikitext2_text
from cimfp4.utils.provenance import REPO_ROOT
from cimfp4.utils.seed import seed_all

NVG1_LOGIC = {"mxfp4": 741.3, "nvfp4": 1297.4}  # e21_nvgate_compare (PARTNER_HANDOFF §9)
BUNDLE_COST = {"mxfp4": 114.43, "nvfp4": 384.52}  # e28_quant_summary


def load_hw() -> dict[str, dict[str, float]]:
    tab = yaml.safe_load((REPO_ROOT / "docs/spec/hw_cost_table.yaml").read_text())
    mx = tab["energy_fj_per_mac"]["MXFP4"]["nominal"]
    nv = tab["energy_fj_per_mac"]["NVFP4"]["nominal"]
    return {
        "mxfp4": {
            "macro_asbuilt": float(mx["total"]),
            "macro_nvg1": NVG1_LOGIC["mxfp4"] + float(mx["sram"]) + float(mx["wires_est"]),
            "bundle": BUNDLE_COST["mxfp4"],
        },
        "nvfp4": {
            "macro_asbuilt": float(nv["total"]),
            "macro_nvg1": NVG1_LOGIC["nvfp4"] + float(nv["sram"]) + float(nv["wires_est"]),
            "bundle": BUNDLE_COST["nvfp4"],
        },
    }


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
    if cfg.nv_act_scale == "static" and any(
        isinstance(m, CIMLinear) and m.static_act_scale for m in model.modules()
    ):
        # Calibrate static NV activation scales over the whole model if needed, then apply only to static NV modules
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="smollm2-360m,qwen2.5-0.5b")
    ap.add_argument("--budgets", default="0.0,0.1,0.2,0.3,0.5,1.0")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--c4-windows", type=int, default=C4_WINDOWS)
    ap.add_argument("--attn-policy", default="mxfp8")
    ap.add_argument("--lmeval", action="store_true")
    ap.add_argument("--lmeval-limit", type=int, default=None)
    ap.add_argument("--lmeval-batch-size", default="auto:4")
    ap.add_argument("--skip-bf16", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "d3_learned_mx_nv")
    args = ap.parse_args()

    seed_all(0)
    models_cfg = yaml.safe_load((REPO_ROOT / "experiments/configs/models.yaml").read_text())
    budgets = [float(b) for b in args.budgets.split(",")]
    hw = load_hw()
    wt2, _ = ("", "") if args.skip_ppl else wikitext2_text("test")
    c4, _ = ("", "") if args.skip_ppl else c4_text()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for mkey in args.models.split(","):
        hf_id = models_cfg[mkey]["hf_id"]
        tok = AutoTokenizer.from_pretrained(hf_id)
        cal_wins = calib_batches(tok, nsamples=32, seqlen=min(args.seqlen, 2048), seed=0)
        # Train gates on a fresh model copy
        m_train = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(args.device)
        gated = train_format_gates(
            m_train,
            cal_wins,
            "mxfp4",
            "nvfp4",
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

        if not args.skip_bf16:
            ref = eval_config(
                hf_id,
                CIMConfig(fmt="bf16", attn_policy="bf16"),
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
            all_rows.append({"model": mkey, "config": "bf16", "nv_frac": 0.0, **ref})

        for b in budgets:
            g = gated[b]
            cfg = CIMConfig(
                fmt="mxfp4",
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
            f_nv = g["hi_mac_frac"]
            e_macro = (1.0 - f_nv) * hw["mxfp4"]["macro_nvg1"] + f_nv * hw["nvfp4"]["macro_nvg1"]
            e_tot = e_macro + (1.0 - f_nv) * hw["mxfp4"]["bundle"] + f_nv * hw["nvfp4"]["bundle"]
            row = {
                "model": mkey,
                "config": f"learned_nv@{b}",
                "nv_frac": round(f_nv, 4),
                "e_macro_nvg1_fj_mac": round(e_macro, 2),
                "e_with_bundle_fj_mac": round(e_tot, 2),
                "e_saving_vs_all_nv_pct": round(100.0 * (1.0 - e_macro / hw["nvfp4"]["macro_nvg1"]), 2),
                "assign": g["assign"],
                **ev,
            }
            all_rows.append(row)
            (args.out / "results.json").write_text(json.dumps(all_rows, indent=2, default=str))
            with (args.out / "summary.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=['model', 'config', 'nv_frac', 'wt2_token_ppl', 'c4_token_ppl', 'e_macro_nvg1_fj_mac', 'e_with_bundle_fj_mac', 'e_saving_vs_all_nv_pct', 'zs_avg'], extrasaction="ignore")
                w.writeheader()
                w.writerows(all_rows)
            print(f"  saved checkpoint ({len(all_rows)} rows) -> {args.out / 'summary.csv'}", flush=True)

    (args.out / "results.json").write_text(json.dumps(all_rows, indent=2, default=str))
    csv_cols = [
        "model",
        "config",
        "nv_frac",
        "wt2_token_ppl",
        "c4_token_ppl",
        "e_macro_nvg1_fj_mac",
        "e_with_bundle_fj_mac",
        "e_saving_vs_all_nv_pct",
    ]
    with (args.out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {args.out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
