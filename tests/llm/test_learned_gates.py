import copy
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from cimfp4.llm.act_calib import apply_nv_act_amax
from cimfp4.llm.cim_linear import CIMLinear
from cimfp4.llm.config import CIMConfig
from cimfp4.llm.learned_gates import train_format_gates
from cimfp4.llm.patch import patch_model


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 64):
        super().__init__()
        self.config = SimpleNamespace(use_cache=False)
        self.embed = nn.Embedding(vocab, dim)
        self.b0 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.b1 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids, labels=None):
        h = self.embed(input_ids)
        h = self.b0(h) + h
        h = self.b1(h) + h
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss)


def test_learned_gates_mx_nv_and_fp4_int8():
    torch.manual_seed(0)
    base = TinyLM()
    batches = [torch.randint(0, 32, (1, 16)) for _ in range(4)]

    # Goal 1: mxfp4 -> nvfp4 with static NV scale
    m1 = copy.deepcopy(base)
    res1 = train_format_gates(
        m1,
        batches,
        "mxfp4",
        "nvfp4",
        [0.0, 0.5, 1.0],
        attn_policy="bf16",
        nv_act_scale="static",
        steps=8,
        device="cpu",
    )
    assert res1[0.0]["hi_mac_frac"] == 0.0
    assert res1[1.0]["hi_mac_frac"] == 1.0
    assert 0.25 <= res1[0.5]["hi_mac_frac"] <= 0.75
    assert set(res1[0.5]["act_amax"]) == {"b0.0", "b0.2", "b1.0", "b1.2"}

    # Verify fmt_overrides plugs directly into partner's patch_model + apply_nv_act_amax
    m_eval = copy.deepcopy(base)
    cfg = CIMConfig(
        fmt="mxfp4",
        nv_act_scale="static",
        attn_policy="bf16",
        fmt_overrides=res1[0.5]["fmt_overrides"],
    )
    info = patch_model(m_eval, cfg)
    assert len(info["patched"]) == 4
    nv_mods = {
        n: res1[0.5]["act_amax"][n]
        for n, mod in m_eval.named_modules()
        if isinstance(mod, CIMLinear) and mod.static_act_scale
    }
    n_applied = apply_nv_act_amax(m_eval, nv_mods)
    assert n_applied == len(res1[0.5]["fmt_overrides"])
    out = m_eval(batches[0])
    assert torch.isfinite(out.logits).all()

    # Goal 2: nvfp4 -> mxint8 with static NV scale
    m2 = copy.deepcopy(base)
    res2 = train_format_gates(
        m2,
        batches,
        "nvfp4",
        "mxint8",
        [0.25],
        attn_policy="bf16",
        nv_act_scale="static",
        steps=8,
        device="cpu",
    )
    assert res2[0.25]["hi_mac_frac"] <= 0.25
    m_eval2 = copy.deepcopy(base)
    patch_model(
        m_eval2,
        CIMConfig(
            fmt="nvfp4", nv_act_scale="static", attn_policy="bf16", fmt_overrides=res2[0.25]["fmt_overrides"]
        ),
    )
    nv_mods2 = {
        n: res2[0.25]["act_amax"][n]
        for n, mod in m_eval2.named_modules()
        if isinstance(mod, CIMLinear) and mod.static_act_scale
    }
    apply_nv_act_amax(m_eval2, nv_mods2)
    assert torch.isfinite(m_eval2(batches[0]).logits).all()
