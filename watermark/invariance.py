"""Exact function-preserving symmetries of timm ViT hosts and their inversion.

Each transform leaves every logit unchanged (up to floating-point rounding) but
moves or rescales the weights that carry keyed watermark patches:

- residual-stream channel permutation (LayerNorm is permutation-equivariant);
- MLP hidden-unit permutation (GELU is elementwise; it is not positively
  homogeneous, so MLP units are permuted but never rescaled);
- attention-head permutation;
- per-head joint q/k channel permutation with reciprocal signed scaling;
- per-head joint v/proj channel permutation with reciprocal signed scaling.

Attacks draw these transforms without any key. The owner keeps the reference
watermarked host, so verification first maps a suspect model back into the
reference coordinate system (canonicalization) and only then reads the keyed
patches. Canonicalization applies the same exact symmetries, so it never
changes the function of the suspect model.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

INVARIANT_ATTACKS = ("mlp_perm", "head_perm", "qk_perm_scale", "vo_perm_scale", "residual_perm", "composite")
# Estimated reciprocal scales are bounded; degenerate (near-zero) channels keep c = 1,
# which is the identity symmetry and therefore always function-preserving.
SCALE_BOUNDS = (1 / 32, 32.0)


def _vit(model: nn.Module) -> nn.Module:
    """Accept a UniversalViT wrapper or a bare timm VisionTransformer."""
    return getattr(model, "model", model)


def check_supported(model: nn.Module) -> None:
    vit = _vit(model)
    if getattr(vit, "reg_token", None) is not None or not isinstance(vit.norm_pre, nn.Identity):
        raise ValueError("Register tokens and pre-norm are outside the supported symmetry set")
    if not isinstance(vit.fc_norm, nn.Identity):
        raise ValueError("fc_norm is outside the supported symmetry set")
    for block in vit.blocks:
        attn = block.attn
        extra_norm = getattr(attn, "norm", nn.Identity())
        if not all(isinstance(m, nn.Identity) for m in (attn.q_norm, attn.k_norm, extra_norm, block.ls1, block.ls2)):
            raise ValueError("q/k norm, attention norm and LayerScale are outside the supported symmetry set")
        if attn.qkv.bias is None or attn.proj.bias is None:
            raise ValueError("Expected biased qkv/proj projections")


# ---------------------------------------------------------------------------
# Exact symmetry primitives (in place)
# ---------------------------------------------------------------------------

@torch.no_grad()
def permute_residual_(model: nn.Module, perm: torch.Tensor) -> None:
    """New residual channel i takes old channel perm[i] everywhere."""
    vit = _vit(model)
    p = perm.to(vit.cls_token.device)
    vit.cls_token.copy_(vit.cls_token[..., p])
    vit.pos_embed.copy_(vit.pos_embed[..., p])
    patch = vit.patch_embed.proj
    patch.weight.copy_(patch.weight[p])
    if patch.bias is not None:
        patch.bias.copy_(patch.bias[p])
    for block in vit.blocks:
        for norm in (block.norm1, block.norm2):
            norm.weight.copy_(norm.weight[p])
            norm.bias.copy_(norm.bias[p])
        block.attn.qkv.weight.copy_(block.attn.qkv.weight[:, p])
        block.attn.proj.weight.copy_(block.attn.proj.weight[p])
        block.attn.proj.bias.copy_(block.attn.proj.bias[p])
        block.mlp.fc1.weight.copy_(block.mlp.fc1.weight[:, p])
        block.mlp.fc2.weight.copy_(block.mlp.fc2.weight[p])
        block.mlp.fc2.bias.copy_(block.mlp.fc2.bias[p])
    vit.norm.weight.copy_(vit.norm.weight[p])
    vit.norm.bias.copy_(vit.norm.bias[p])
    vit.head.weight.copy_(vit.head.weight[:, p])


@torch.no_grad()
def permute_mlp_(block: nn.Module, perm: torch.Tensor) -> None:
    p = perm.to(block.mlp.fc1.weight.device)
    block.mlp.fc1.weight.copy_(block.mlp.fc1.weight[p])
    block.mlp.fc1.bias.copy_(block.mlp.fc1.bias[p])
    block.mlp.fc2.weight.copy_(block.mlp.fc2.weight[:, p])


def _qkv_views(block: nn.Module):
    attn = block.attn
    heads, head_dim = attn.num_heads, attn.head_dim
    weight = attn.qkv.weight.view(3, heads, head_dim, -1)
    bias = attn.qkv.bias.view(3, heads, head_dim)
    proj = attn.proj.weight.view(attn.proj.weight.shape[0], heads, head_dim)
    return weight, bias, proj


@torch.no_grad()
def permute_heads_(block: nn.Module, perm: torch.Tensor) -> None:
    weight, bias, proj = _qkv_views(block)
    p = perm.to(weight.device)
    weight.copy_(weight[:, p])
    bias.copy_(bias[:, p])
    proj.copy_(proj[:, p])


@torch.no_grad()
def transform_qk_(block: nn.Module, head: int, perm: torch.Tensor, scale: torch.Tensor) -> None:
    """q_i <- c_i q_perm[i] and k_i <- k_perm[i] / c_i keep every q.k score."""
    weight, bias, _ = _qkv_views(block)
    p, c = perm.to(weight.device), scale.to(weight.device, weight.dtype)
    weight[0, head].copy_(weight[0, head][p] * c[:, None])
    bias[0, head].copy_(bias[0, head][p] * c)
    weight[1, head].copy_(weight[1, head][p] / c[:, None])
    bias[1, head].copy_(bias[1, head][p] / c)


@torch.no_grad()
def transform_vo_(block: nn.Module, head: int, perm: torch.Tensor, scale: torch.Tensor) -> None:
    """v_i <- c_i v_perm[i] and proj[:, i] <- proj[:, perm[i]] / c_i keep the head output."""
    weight, bias, proj = _qkv_views(block)
    p, c = perm.to(weight.device), scale.to(weight.device, weight.dtype)
    weight[2, head].copy_(weight[2, head][p] * c[:, None])
    bias[2, head].copy_(bias[2, head][p] * c)
    proj[:, head].copy_(proj[:, head][:, p] / c[None, :])


# ---------------------------------------------------------------------------
# Keyless attacks
# ---------------------------------------------------------------------------

def _signed_scales(count: int, generator: torch.Generator, low: float = 0.5, high: float = 2.0) -> torch.Tensor:
    magnitude = torch.empty(count).uniform_(math.log(low), math.log(high), generator=generator).exp()
    sign = torch.where(torch.rand(count, generator=generator) < 0.5, -1.0, 1.0)
    return magnitude * sign


@torch.no_grad()
def apply_invariant_attack_(model: nn.Module, name: str, seed: int) -> dict:
    """Apply one keyless function-preserving attack and describe it."""
    if name not in INVARIANT_ATTACKS:
        raise ValueError(f"Unknown invariant attack: {name}")
    check_supported(model)
    vit = _vit(model)
    generator = torch.Generator().manual_seed(int(seed))
    parts = ("mlp_perm", "head_perm", "qk_perm_scale", "vo_perm_scale", "residual_perm") if name == "composite" else (name,)
    for part in parts:
        for block in vit.blocks:
            attn = block.attn
            if part == "mlp_perm":
                permute_mlp_(block, torch.randperm(block.mlp.fc1.weight.shape[0], generator=generator))
            elif part == "head_perm":
                permute_heads_(block, torch.randperm(attn.num_heads, generator=generator))
            elif part in ("qk_perm_scale", "vo_perm_scale"):
                transform = transform_qk_ if part == "qk_perm_scale" else transform_vo_
                for head in range(attn.num_heads):
                    transform(block, head, torch.randperm(attn.head_dim, generator=generator),
                              _signed_scales(attn.head_dim, generator))
        if part == "residual_perm":
            permute_residual_(vit, torch.randperm(vit.cls_token.shape[-1], generator=generator))
    return {"attack": name, "components": list(parts), "seed": int(seed),
            "scale_range": [0.5, 2.0] if any("scale" in p for p in parts) else None, "key_access": False}


# ---------------------------------------------------------------------------
# Owner-side canonicalization against the reference host
# ---------------------------------------------------------------------------

def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _assign(similarity: torch.Tensor) -> tuple[torch.Tensor, str]:
    """perm[i] is the suspect index matched to reference index i (maximum total similarity).

    If every reference row has a distinct best suspect column, that assignment
    reaches the row-wise upper bound and is therefore optimal; otherwise solve
    the linear assignment problem exactly.
    """
    greedy = similarity.argmax(dim=1)
    if torch.unique(greedy).numel() == greedy.numel():
        return greedy, "greedy_optimal"
    _, cols = linear_sum_assignment(similarity.detach().double().cpu().numpy(), maximize=True)
    return torch.as_tensor(cols, device=similarity.device, dtype=torch.long), "hungarian"


def _record(similarity: torch.Tensor, perm: torch.Tensor, method: str) -> dict:
    index = torch.arange(len(perm), device=perm.device)
    matched = similarity[index, perm]
    return {"identity_fraction": float((perm == index).float().mean()),
            "mean_matched_similarity": float(matched.mean()),
            "min_matched_similarity": float(matched.min()), "method": method}


def _summarize(records: list[dict]) -> dict:
    return {"identity_fraction": sum(r["identity_fraction"] for r in records) / len(records),
            "mean_matched_similarity": sum(r["mean_matched_similarity"] for r in records) / len(records),
            "min_matched_similarity": min(r["min_matched_similarity"] for r in records),
            "hungarian_calls": sum(r["method"] == "hungarian" for r in records), "assignments": len(records)}


def _residual_features(vit: nn.Module) -> torch.Tensor:
    patch = vit.patch_embed.proj
    parts = [patch.weight.flatten(1), vit.cls_token[0, 0][:, None], vit.pos_embed[0].T]
    if patch.bias is not None:
        parts.append(patch.bias[:, None])
    return torch.cat(parts, dim=1).float()


def _mlp_features(block: nn.Module) -> torch.Tensor:
    return torch.cat([block.mlp.fc1.weight, block.mlp.fc1.bias[:, None], block.mlp.fc2.weight.T], dim=1).float()


def _head_features(block: nn.Module) -> torch.Tensor:
    """Per-head q^T k and proj v products, invariant to every within-head transform."""
    weight, _, proj = _qkv_views(block)
    weight, proj = weight.float(), proj.float()
    rows = [torch.cat([(weight[0, h].T @ weight[1, h]).flatten(), (proj[:, h] @ weight[2, h]).flatten()])
            for h in range(weight.shape[1])]
    return torch.stack(rows)


def _paired_assignment(ref_a, sus_a, ref_b, sus_b):
    """Joint channel match for two tensors that share one permutation, up to sign and scale."""
    similarity = ((_unit(ref_a) @ _unit(sus_a).T).abs() + (_unit(ref_b) @ _unit(sus_b).T).abs()) / 2
    perm, method = _assign(similarity)
    return perm, _record(similarity, perm, method)


def _reciprocal_scale(ref_a, sus_a, ref_b, sus_b):
    """c with c*sus_a ~ ref_a and sus_b/c ~ ref_b (geometric mean of both estimates).

    Channels where any of the four rows is (near) zero, for example after heavy
    quantization or pruning, carry no scale information and keep c = 1.
    """
    norms = torch.stack([ref_a.norm(dim=1), sus_a.norm(dim=1), ref_b.norm(dim=1), sus_b.norm(dim=1)])
    sign = torch.where((sus_a * ref_a).sum(1) >= 0, 1.0, -1.0).to(sus_a)
    magnitude = torch.sqrt(norms[0] / norms[1].clamp_min(1e-12) * norms[3] / norms[2].clamp_min(1e-12))
    magnitude = magnitude.clamp(*SCALE_BOUNDS)
    valid = (norms.min(0).values > 1e-8) & torch.isfinite(magnitude)
    return torch.where(valid, sign * magnitude, torch.ones_like(magnitude))


@torch.no_grad()
def canonicalize_(suspect: nn.Module, reference: nn.Module) -> dict:
    """Map the suspect model into the reference coordinate system using exact symmetries only."""
    check_supported(suspect)
    check_supported(reference)
    s, r = _vit(suspect), _vit(reference)
    if [tuple(p.shape) for p in s.blocks.parameters()] != [tuple(p.shape) for p in r.blocks.parameters()]:
        raise ValueError("Suspect and reference transformer blocks differ in shape")
    started = time.perf_counter()
    similarity = _unit(_residual_features(r)) @ _unit(_residual_features(s)).T
    perm, method = _assign(similarity)
    residual = _record(similarity, perm, method)
    permute_residual_(s, perm)
    stages = {"mlp": [], "heads": [], "qk": [], "vo": []}
    for bs, br in zip(s.blocks, r.blocks):
        similarity = _unit(_mlp_features(br)) @ _unit(_mlp_features(bs)).T
        perm, method = _assign(similarity)
        stages["mlp"].append(_record(similarity, perm, method))
        permute_mlp_(bs, perm)

        similarity = _unit(_head_features(br)) @ _unit(_head_features(bs)).T
        perm, method = _assign(similarity)
        stages["heads"].append(_record(similarity, perm, method))
        permute_heads_(bs, perm)

        w_r, b_r, p_r = _qkv_views(br)
        for head in range(br.attn.num_heads):
            w_s, b_s, _ = _qkv_views(bs)
            rq = torch.cat([w_r[0, head], b_r[0, head][:, None]], 1).float()
            rk = torch.cat([w_r[1, head], b_r[1, head][:, None]], 1).float()
            sq = torch.cat([w_s[0, head], b_s[0, head][:, None]], 1).float()
            sk = torch.cat([w_s[1, head], b_s[1, head][:, None]], 1).float()
            perm, record = _paired_assignment(rq, sq, rk, sk)
            stages["qk"].append(record)
            transform_qk_(bs, head, perm, _reciprocal_scale(rq, sq[perm], rk, sk[perm]))

            w_s, b_s, p_s = _qkv_views(bs)
            rv = torch.cat([w_r[2, head], b_r[2, head][:, None]], 1).float()
            sv = torch.cat([w_s[2, head], b_s[2, head][:, None]], 1).float()
            ro, so = p_r[:, head].T.float(), p_s[:, head].T.float()
            perm, record = _paired_assignment(rv, sv, ro, so)
            stages["vo"].append(record)
            transform_vo_(bs, head, perm, _reciprocal_scale(rv, sv[perm], ro, so[perm]))
    return {"residual": residual, **{name: _summarize(rows) for name, rows in stages.items()},
            "seconds": time.perf_counter() - started}


@torch.no_grad()
def function_gap(model_a: nn.Module, model_b: nn.Module, images: torch.Tensor) -> dict:
    """Max absolute logit difference and top-1 agreement in strict FP32."""
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    was = model_a.training, model_b.training
    try:
        model_a.eval()
        model_b.eval()
        a, b = model_a(images).float(), model_b(images).float()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        model_a.train(was[0])
        model_b.train(was[1])
    return {"samples": int(images.shape[0]), "max_abs_logit_error": float((a - b).abs().max()),
            "max_abs_logit": float(a.abs().max()), "top1_agreement": float(a.argmax(1).eq(b.argmax(1)).float().mean())}
