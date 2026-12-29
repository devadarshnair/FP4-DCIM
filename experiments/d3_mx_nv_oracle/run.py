"""D3 block-level oracle: 32-element MXFP4 block vs. two 16-element NVFP4 blocks on shared v2 hardware.

Compares per-32-element distortion (MSE / SQNR) against v2 hardware energy from docs/spec/hw_cost_table.yaml
(nominal macro + NV_GATE=1 logic + optional V3 6.5% mixed-stream penalty) before building any adaptive RTL.

Run:
  python experiments/d3_mx_nv_oracle/run.py --synthetic
  python experiments/d3_mx_nv_oracle/run.py --model HuggingFaceTB/SmolLM2-360M --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from cimfp4.formats.mx_quant import dequantize, quantize_mxfp4
from cimfp4.formats.nv_quant import quantize_nvfp4
from cimfp4.utils.provenance import REPO_ROOT

# Measured NV_GATE=1 & V3 constants from PARTNER_HANDOFF.md §9 (e21_nvgate_compare)
NVG1_LOGIC_MX = 741.3
NVG1_LOGIC_NV = 1297.4
MIXED_STREAM_PENALTY = 0.065  # V3: +6.5% mixed MX/NV stream overhead on v2


def load_hw_costs() -> dict[str, float]:
    tab = yaml.safe_load((REPO_ROOT / "docs/spec/hw_cost_table.yaml").read_text())
    mx = tab["energy_fj_per_mac"]["MXFP4"]["nominal"]
    nv = tab["energy_fj_per_mac"]["NVFP4"]["nominal"]
    return {
        "mx_macro_asbuilt": float(mx["total"]),
        "nv_macro_asbuilt": float(nv["total"]),
        "mx_macro_nvg1": NVG1_LOGIC_MX + float(mx["sram"]) + float(mx["wires_est"]),
        "nv_macro_nvg1": NVG1_LOGIC_NV + float(nv["sram"]) + float(nv["wires_est"]),
        "mixed_penalty": MIXED_STREAM_PENALTY,
    }


def block_pair_errors(
    arr: np.ndarray, rule: str = "ocp_v11", nv_conv: str = "hw"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-32-element-unit (err_mx, err_nv, energy_l2) flattened across rows and 32-el units."""
    v = np.asarray(arr, dtype=np.float32)
    k = v.shape[-1]
    assert k % 32 == 0, k
    q_mx = dequantize(quantize_mxfp4(v, rule=rule)).reshape(-1, k // 32, 32)
    q_nv = dequantize(quantize_nvfp4(v, convention=nv_conv)).reshape(-1, k // 32, 32)
    vb = v.astype(np.float64).reshape(-1, k // 32, 32)
    err_mx = ((vb - q_mx) ** 2).sum(axis=-1).ravel()
    err_nv = ((vb - q_nv) ** 2).sum(axis=-1).ravel()
    sig_l2 = (vb**2).sum(axis=-1).ravel()
    return err_mx, err_nv, sig_l2


def sweep_oracle(
    err_mx: np.ndarray,
    err_nv: np.ndarray,
    sig_l2: np.ndarray,
    hw: dict[str, float],
    fractions: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
) -> list[dict]:
    """Greedy/Lagrangian oracle ranking 32-element units by MSE reduction (err_mx - err_nv)."""
    gain = err_mx - err_nv
    order = np.argsort(-gain)
    n = len(gain)
    tot_sig = float(sig_l2.sum()) + 1e-30
    emx = hw["mx_macro_nvg1"]
    env = hw["nv_macro_nvg1"]
    rows = []
    for f in fractions:
        m = int(round(f * n))
        pick = order[:m]
        sel = np.zeros(n, dtype=bool)
        sel[pick] = True
        tot_err = float(np.where(sel, err_nv, err_mx).sum())
        sqnr_db = 10.0 * np.log10(tot_sig / max(tot_err, 1e-30))
        e_ideal = (1.0 - f) * emx + f * env
        pen = 1.0 + (hw["mixed_penalty"] if 0.0 < f < 1.0 else 0.0)
        e_mixed = e_ideal * pen
        rows.append(
            {
                "nv_frac": round(f, 3),
                "sqnr_db": round(float(sqnr_db), 3),
                "mse_ratio_vs_mx": round(tot_err / max(float(err_mx.sum()), 1e-30), 4),
                "e_fj_mac_ideal": round(e_ideal, 2),
                "e_fj_mac_with_v3_penalty": round(e_mixed, 2),
                "e_ratio_vs_all_nv": round(e_mixed / env, 4),
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "d3_oracle")
    args = ap.parse_args()

    hw = load_hw_costs()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.synthetic or not args.model:
        rng = np.random.default_rng(0)
        # Heavy-tailed synthetic tensor mixing smooth blocks and outlier blocks
        x = rng.standard_normal((64, 512)).astype(np.float32)
        x[::4, :32] *= 8.0
        emx, env, sig = block_pair_errors(x)
        rows = sweep_oracle(emx, env, sig, hw)
        summary = {"source": "synthetic", "hw_costs": hw, "oracle_curve": rows}
    else:
        import torch
        from transformers import AutoModelForCausalLM

        m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
        emx_l, env_l, sig_l = [], [], []
        for name, mod in m.named_modules():
            if isinstance(mod, torch.nn.Linear) and "lm_head" not in name and mod.in_features % 32 == 0:
                emx_i, env_i, sig_i = block_pair_errors(mod.weight.detach().float().cpu().numpy())
                emx_l.append(emx_i)
                env_l.append(env_i)
                sig_l.append(sig_i)
        rows = sweep_oracle(np.concatenate(emx_l), np.concatenate(env_l), np.concatenate(sig_l), hw)
        summary = {"source": args.model, "hw_costs": hw, "oracle_curve": rows}

    (args.out / "oracle.json").write_text(json.dumps(summary, indent=2))
    with (args.out / "oracle.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
