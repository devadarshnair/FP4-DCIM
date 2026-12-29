"""Differentiable per-layer format gates (Goal 1: MXFP4<->NVFP4; Goal 2: FP4<->MXINT8) on cimfp4.

Matches cimfp4's exact arithmetic (OCP MX v1.1, T6.6 static NV activation tensor scale, MXFP8 attention
BMMs, TF32 off, deterministic seeds) and exports `fmt_overrides` compatible with `cimfp4.llm.patch_model`.
"""

from __future__ import annotations

import gc
import time
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.fakequant import no_tf32
from ..utils.seed import seed_all
from .attn_quant import install as install_attn
from .cim_linear import CIMLinear, fake_quant
from .config import CIMConfig


def _block_size(fmt: str) -> int:
    return 16 if fmt == "nvfp4" else 32


class LearnedGateLinear(nn.Module):
    """Wraps a Linear/Conv1D layer with a straight-through differentiable gate between (fmt_lo, fmt_hi)."""

    def __init__(
        self,
        name: str,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        cfg_lo: CIMConfig,
        cfg_hi: CIMConfig,
        w_lo: torch.Tensor | None = None,
        w_hi: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.out_features, self.in_features = weight.shape
        self.cfg_lo = cfg_lo
        self.cfg_hi = cfg_hi
        self.register_buffer("fp_weight", weight.detach())
        if bias is not None:
            self.register_buffer("bias", bias.detach())
        else:
            self.bias = None
        with torch.no_grad():
            wl = w_lo.detach() if w_lo is not None else fake_quant(weight.float(), cfg_lo).to(weight.dtype)
            wh = w_hi.detach() if w_hi is not None else fake_quant(weight.float(), cfg_hi).to(weight.dtype)
        self.register_buffer("w_lo", wl)
        self.register_buffer("w_hi", wh)
        self.act_amax: float | None = None
        self._calib_amax: torch.Tensor | None = None
        self.gate = nn.Parameter(torch.zeros((), device=weight.device, dtype=torch.float32))
        self.T = 1.0

    def _amax_for(self, cfg: CIMConfig) -> float | None:
        if cfg.fmt == "nvfp4" and cfg.nv_act_scale == "static":
            if self.act_amax is None:
                raise RuntimeError(f"static NVFP4 act_amax not calibrated for {self.name}")
            return self.act_amax
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._calib_amax is not None:
            with torch.no_grad():
                self._calib_amax = torch.maximum(self._calib_amax, x.detach().abs().amax().float())
            with no_tf32():
                y = F.linear(
                    x.float(), self.fp_weight.float(), None if self.bias is None else self.bias.float()
                )
            return y.to(x.dtype)

        xf = x.float()
        xd = xf.detach()
        q_lo = fake_quant(xd, self.cfg_lo, self._amax_for(self.cfg_lo))
        q_hi = fake_quant(xd, self.cfg_hi, self._amax_for(self.cfg_hi))
        xa = (xf + (q_lo - xd)).to(self.w_lo.dtype)
        xb = (xf + (q_hi - xd)).to(self.w_hi.dtype)
        s = torch.sigmoid(self.gate / self.T).to(xf.dtype)
        with no_tf32():
            ya = F.linear(xa, self.w_lo).float()
            yb = F.linear(xb, self.w_hi).float()
            y = (1.0 - s) * ya + s * yb
            if self.bias is not None:
                y = y + self.bias.float()
        return y.to(x.dtype)


def _patch_for_gates(
    model: nn.Module,
    cfg_lo: CIMConfig,
    cfg_hi: CIMConfig,
    gptq_weights: dict[str, dict[str, torch.Tensor]] | None = None,
) -> dict[str, LearnedGateLinear]:
    model.requires_grad_(False)
    layers: dict[str, LearnedGateLinear] = {}
    for pname, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{pname}.{cname}" if pname else cname
            if any(tok in full for tok in cfg_lo.exclude):
                continue
            if isinstance(child, nn.Linear):
                w = child.weight.data
                b = child.bias.data if child.bias is not None else None
            elif type(child).__name__ == "Conv1D":
                w = child.weight.data.t().contiguous()
                b = child.bias.data
            elif isinstance(child, CIMLinear):
                w = child.weight.data
                b = child.bias.data if child.bias is not None else None
            else:
                continue
            gw = (gptq_weights or {}).get(full, {})
            gl = LearnedGateLinear(
                full, w, b, cfg_lo, cfg_hi, w_lo=gw.get(cfg_lo.fmt), w_hi=gw.get(cfg_hi.fmt)
            )
            setattr(mod, cname, gl)
            layers[full] = gl
    if hasattr(model, "config") and (cfg_lo.fmt != "bf16" or cfg_lo.attn_policy != "bf16"):
        install_attn(model, cfg_lo.attn_policy)
    return layers


@torch.no_grad()
def _calibrate_static_nv(model: nn.Module, layers: dict[str, LearnedGateLinear], calib_batches, device: str):
    """Calibrate static per-layer activation amax (T6.6) before gate training."""
    for m in layers.values():
        m._calib_amax = torch.zeros((), dtype=torch.float32, device=m.fp_weight.device)
    try:
        for b in calib_batches:
            model(b.to(device))
        amax = {n: float(m._calib_amax) for n, m in layers.items()}
    finally:
        for m in layers.values():
            m._calib_amax = None
    for n, m in layers.items():
        m.act_amax = amax[n]
    return amax


def _fill_budget(
    layers: dict[str, LearnedGateLinear], ranked: list[str], budget: float, fmt_lo: str, fmt_hi: str
) -> tuple[dict[str, str], float]:
    tot = sum(m.out_features * m.in_features for m in layers.values())
    sel: set[str] = set()
    acc = 0
    for k in ranked:
        if budget <= 0.0:
            break
        if acc / tot >= budget:
            break
        sel.add(k)
        acc += layers[k].out_features * layers[k].in_features
    assign = {k: (fmt_hi if k in sel else fmt_lo) for k in layers}
    return assign, acc / tot


def train_format_gates(
    model: nn.Module,
    calib_batches: list[torch.Tensor],
    fmt_lo: str,
    fmt_hi: str,
    budgets: list[float],
    *,
    scale_rule: str = "ocp_v11",
    nv_convention: str = "hw",
    nv_act_scale: str = "static",
    attn_policy: str = "mxfp8",
    exclude: tuple[str, ...] = ("lm_head", "embed", "wte", "wpe"),
    steps: int = 150,
    lr: float = 0.05,
    seed: int = 0,
    device: str = "cuda",
    gptq_weights: dict[str, dict[str, torch.Tensor]] | None = None,
    log=print,
) -> dict[float, dict]:
    """Train per-layer gates between fmt_lo and fmt_hi on a copy/in-place patched model.

    Note: mutates `model` by replacing linears with LearnedGateLinear during training. Pass a freshly
    loaded model (or restore afterward). Returns {budget: {assign, fmt_overrides, hi_mac_frac, ...}}.
    """
    seed_all(seed)
    cfg_lo = CIMConfig(
        fmt=fmt_lo,
        scale_rule=scale_rule,
        nv_convention=nv_convention,
        nv_act_scale=nv_act_scale,
        attn_policy=attn_policy,
        exclude=exclude,
    )
    cfg_hi = replace(cfg_lo, fmt=fmt_hi)
    layers = _patch_for_gates(model, cfg_lo, cfg_hi, gptq_weights=gptq_weights)
    if not layers:
        raise ValueError("no linear layers matched for gate training")

    act_amax: dict[str, float] | None = None
    if nv_act_scale == "static" and "nvfp4" in (fmt_lo, fmt_hi):
        act_amax = _calibrate_static_nv(model, layers, calib_batches, device)

    tot_macs = sum(m.out_features * m.in_features for m in layers.values())
    macs = {k: float(m.out_features * m.in_features) for k, m in layers.items()}
    try:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    except Exception:
        pass

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    model.train()
    results: dict[float, dict] = {}
    for tgt in budgets:
        if tgt <= 0.0 or tgt >= 1.0:
            fmt = fmt_hi if tgt >= 1.0 else fmt_lo
            asg = {k: fmt for k in layers}
            ov = tuple((k, fmt_hi) for k in layers) if tgt >= 1.0 else ()
            results[tgt] = {
                "assign": asg,
                "fmt_overrides": ov,
                "hi_mac_frac": 1.0 if tgt >= 1.0 else 0.0,
                "act_amax": act_amax,
                "gates": {k: (1.0 if tgt >= 1.0 else -1.0) for k in layers},
            }
            continue

        for m in layers.values():
            m.gate.data.zero_()
        opt = torch.optim.Adam([m.gate for m in layers.values()], lr=lr)
        lam = 1.0
        t0 = time.time()
        for step in range(steps):
            T = max(0.2, 1.0 - step / max(steps, 1))
            for m in layers.values():
                m.T = T
            x = calib_batches[step % len(calib_batches)][:, :512].to(device)
            try:
                out = model(x, labels=x)
            except TypeError:
                out = model(x)
            logits = out.logits if hasattr(out, "logits") else out
            ce = (
                out.loss
                if getattr(out, "loss", None) is not None
                else F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            )
            s = {k: torch.sigmoid(m.gate / T) for k, m in layers.items()}
            frac = sum(s[k] * macs[k] for k in layers) / tot_macs
            loss = ce + lam * frac
            opt.zero_grad()
            loss.backward()
            opt.step()
            lam = max(0.0, lam + 2.0 * (float(frac.detach()) - tgt))
            if step % 25 == 0 or step == steps - 1:
                log(
                    f"  [gate {fmt_lo}->{fmt_hi} b={tgt:.2f}] step={step:3d}/{steps} "
                    f"ce={float(ce.detach()):.3f} frac={float(frac.detach()):.3f} "
                    f"lam={lam:.2f} {time.time() - t0:.1f}s"
                )

        ranked = sorted(layers, key=lambda k: -float(layers[k].gate.detach()))
        asg, hi_frac = _fill_budget(layers, ranked, tgt, fmt_lo, fmt_hi)
        ov = tuple((k, fmt_hi) for k, v in asg.items() if v == fmt_hi)
        results[tgt] = {
            "assign": asg,
            "fmt_overrides": ov,
            "hi_mac_frac": hi_frac,
            "act_amax": act_amax,
            "gates": {k: float(layers[k].gate.detach()) for k in layers},
        }

    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results
