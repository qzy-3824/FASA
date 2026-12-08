# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def wrap_pi_half(angle: Tensor) -> Tensor:
    return (angle + math.pi / 2) % math.pi - math.pi / 2


class RoleGuidedSlotPurifier(nn.Module):
    """Role-guided 3-slot purifier for SAT tokens.

    It decomposes existing SAT tokens into foreground, boundary and background
    roles, then applies a zero-initialized residual to keep the initial behavior
    identical to the base SAT.
    """

    def __init__(self,
                 embed_dims: int,
                 num_iters: int = 2,
                 residual_scale: float = 0.08,
                 role_bias_scale: float = 1.0) -> None:
        super().__init__()
        self.embed_dims = int(embed_dims)
        self.num_iters = int(num_iters)
        self.residual_scale = float(residual_scale)
        self.role_bias_scale = float(role_bias_scale)
        self.role_embed = nn.Parameter(torch.zeros(3, embed_dims))
        self.to_q = nn.Linear(embed_dims, embed_dims, bias=False)
        self.to_k = nn.Linear(embed_dims, embed_dims, bias=False)
        self.to_v = nn.Linear(embed_dims, embed_dims, bias=False)
        self.gru = nn.GRUCell(embed_dims, embed_dims)
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, embed_dims * 2),
            nn.GELU(),
            nn.Linear(embed_dims * 2, embed_dims))
        self.residual = nn.Sequential(
            nn.LayerNorm(embed_dims * 7),
            nn.Linear(embed_dims * 7, embed_dims * 2),
            nn.GELU(),
            nn.Linear(embed_dims * 2, embed_dims))
        nn.init.trunc_normal_(self.role_embed, std=0.02)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def _role_prior(self, layout: Tensor, valid_tokens: int) -> Tensor:
        geom = layout[:valid_tokens]
        major = geom[:, 0]
        minor = geom[:, 1]
        endpoint = geom[:, 2].abs()
        grid_flag = geom[:, 3]
        fg = -((major / 0.35).square() + (minor / 0.35).square())
        bd = 2.5 * minor.abs() + 0.35 * grid_flag - 0.25 * endpoint
        bg = 1.2 * endpoint + 0.8 * major.abs() + 0.4 * minor.abs()
        prior = torch.stack([fg, bd, bg], dim=-1)
        prior = prior - prior.mean(dim=-1, keepdim=True)
        return prior * self.role_bias_scale

    def forward(self, token_feat: Tensor, layout: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        # token_feat includes the error token; slot decomposition uses sampled
        # spatial tokens and conditions the error token through the residual path.
        n_obj, num_tokens, dim = token_feat.shape
        valid_tokens = min(layout.size(0) - 1, num_tokens - 1)
        if n_obj == 0 or valid_tokens <= 0:
            zero = token_feat.sum() * 0
            return token_feat, dict(
                slot_fg_mean=zero,
                slot_bd_mean=zero,
                slot_bg_mean=zero,
                slot_entropy=zero,
                slot_bg_dominance=zero,
                slot_residual_norm=zero)

        x = token_feat[:, :valid_tokens]
        prior = self._role_prior(layout, valid_tokens).to(device=x.device, dtype=x.dtype)
        init_w = F.softmax(prior.transpose(0, 1), dim=-1)  # [3, T]
        slots = torch.einsum('kt,ntd->nkd', init_w, x)
        slots = slots + self.role_embed.to(dtype=x.dtype).unsqueeze(0)

        k = self.to_k(x)
        v = self.to_v(x)
        scale = float(dim) ** -0.5
        attn = x.new_zeros((n_obj, valid_tokens, 3))
        for _ in range(max(self.num_iters, 1)):
            q = self.to_q(slots)
            logits = torch.einsum('nkd,ntd->ntk', q, k) * scale
            logits = logits + prior.unsqueeze(0)
            attn = F.softmax(logits, dim=-1)
            attn_norm = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
            updates = torch.einsum('ntk,ntd->nkd', attn_norm, v)
            slots_prev = slots
            slots = self.gru(updates.reshape(-1, dim), slots_prev.reshape(-1, dim)).view(n_obj, 3, dim)
            slots = slots + self.slot_mlp(slots)

        fg = slots[:, 0].unsqueeze(1).expand(-1, num_tokens, -1)
        bd = slots[:, 1].unsqueeze(1).expand(-1, num_tokens, -1)
        bg = slots[:, 2].unsqueeze(1).expand(-1, num_tokens, -1)
        full_attn = token_feat.new_zeros((n_obj, num_tokens, 3))
        full_attn[:, :valid_tokens] = attn
        full_attn[:, valid_tokens:] = full_attn[:, :valid_tokens].mean(dim=1, keepdim=True)
        fg_m = full_attn[..., 0:1]
        bd_m = full_attn[..., 1:2]
        bg_m = full_attn[..., 2:3]
        residual_in = torch.cat([
            token_feat,
            fg_m * token_feat,
            bd_m * token_feat,
            bg_m * token_feat,
            fg - bg,
            bd - bg,
            fg + bd,
        ], dim=-1)
        delta = self.residual(residual_in)
        purified = token_feat + self.residual_scale * delta
        entropy = -(attn * attn.clamp(min=1e-6).log()).sum(dim=-1).mean()
        stats = dict(
            slot_fg_mean=attn[..., 0].mean().detach(),
            slot_bd_mean=attn[..., 1].mean().detach(),
            slot_bg_mean=attn[..., 2].mean().detach(),
            slot_entropy=entropy.detach(),
            slot_bg_dominance=(attn[..., 2] > attn[..., 0]).to(attn.dtype).mean().detach(),
            slot_residual_norm=delta.detach().norm(dim=-1).mean())
        return purified, stats


class ObjectCentricSlotAxisTokenizer(nn.Module):
    """Object-centric slot-guided axis token constructor.

    Unlike RoleGuidedSlotPurifier, this module works before the Transformer
    encoder. It decomposes sampled local tokens into foreground, boundary and
    background roles, then reconstructs the ordered SAT token sequence by
    role-aware pooling. SLOT decides what each axis token should attend to;
    SAT then models the ordered geometry.
    """

    def __init__(self,
                 embed_dims: int,
                 num_iters: int = 2,
                 blend: float = 0.35,
                 role_bias_scale: float = 1.2,
                 kernel_sigma_major: float = 0.22,
                 kernel_sigma_minor: float = 0.30,
                 eps_keep: float = 0.08,
                 adaptive_prior_scale: float = 0.6,
                 quality_scale: float = 1.0,
                 purify_tokens: bool = False,
                 purify_scale: float = 0.08,
                 fg_bg_temperature: float = 1.0,
                 adaptive_residual_gate: bool = False,
                 adaptive_residual_scale: float = 0.12,
                 adaptive_residual_init: float = 0.35,
                 role_aware_reconstruction: bool = True) -> None:
        super().__init__()
        self.embed_dims = int(embed_dims)
        self.num_iters = int(num_iters)
        self.blend = float(blend)
        self.role_bias_scale = float(role_bias_scale)
        self.kernel_sigma_major = float(kernel_sigma_major)
        self.kernel_sigma_minor = float(kernel_sigma_minor)
        self.eps_keep = float(eps_keep)
        self.adaptive_prior_scale = float(adaptive_prior_scale)
        self.quality_scale = float(quality_scale)
        self.purify_tokens = bool(purify_tokens)
        self.purify_scale = float(purify_scale)
        self.fg_bg_temperature = float(fg_bg_temperature)
        self.adaptive_residual_gate = bool(adaptive_residual_gate)
        self.adaptive_residual_scale = float(adaptive_residual_scale)
        self.adaptive_residual_init = float(adaptive_residual_init)
        self.role_aware_reconstruction = bool(role_aware_reconstruction)
        self.role_embed = nn.Parameter(torch.zeros(3, embed_dims))
        self.to_q = nn.Linear(embed_dims, embed_dims, bias=False)
        self.to_k = nn.Linear(embed_dims, embed_dims, bias=False)
        self.to_v = nn.Linear(embed_dims, embed_dims, bias=False)
        self.gru = nn.GRUCell(embed_dims, embed_dims)
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, embed_dims * 2),
            nn.GELU(),
            nn.Linear(embed_dims * 2, embed_dims))
        self.context_proj = nn.Sequential(
            nn.LayerNorm(embed_dims * 4),
            nn.Linear(embed_dims * 4, embed_dims),
            nn.GELU(),
            nn.Linear(embed_dims, embed_dims))
        self.feature_role_head = nn.Sequential(
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, embed_dims),
            nn.GELU(),
            nn.Linear(embed_dims, 3))
        self.quality_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 5),
            nn.Linear(embed_dims * 5, embed_dims),
            nn.GELU(),
            nn.Linear(embed_dims, 1))
        self.fg_purity_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 5),
            nn.Linear(embed_dims * 5, embed_dims),
            nn.GELU(),
            nn.Linear(embed_dims, 1))
        self.bd_reliability_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 5),
            nn.Linear(embed_dims * 5, embed_dims),
            nn.GELU(),
            nn.Linear(embed_dims, 1))
        self.purify_proj = nn.Sequential(
            nn.LayerNorm(embed_dims * 6),
            nn.Linear(embed_dims * 6, embed_dims),
            nn.GELU(),
            nn.Linear(embed_dims, embed_dims))
        self.adaptive_gate_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 4),
            nn.Linear(embed_dims * 4, embed_dims),
            nn.GELU(),
            nn.Linear(embed_dims, 1))
        nn.init.trunc_normal_(self.role_embed, std=0.02)
        nn.init.zeros_(self.context_proj[-1].weight)
        nn.init.zeros_(self.context_proj[-1].bias)
        nn.init.zeros_(self.feature_role_head[-1].weight)
        nn.init.zeros_(self.feature_role_head[-1].bias)
        nn.init.zeros_(self.quality_head[-1].weight)
        nn.init.zeros_(self.quality_head[-1].bias)
        nn.init.zeros_(self.fg_purity_head[-1].weight)
        nn.init.zeros_(self.fg_purity_head[-1].bias)
        nn.init.zeros_(self.bd_reliability_head[-1].weight)
        nn.init.zeros_(self.bd_reliability_head[-1].bias)
        nn.init.zeros_(self.purify_proj[-1].weight)
        nn.init.zeros_(self.purify_proj[-1].bias)
        nn.init.zeros_(self.adaptive_gate_head[-1].weight)
        init_gate = min(max(self.adaptive_residual_init, 1e-4), 1 - 1e-4)
        nn.init.constant_(self.adaptive_gate_head[-1].bias, math.log(init_gate / (1 - init_gate)))

    def _role_prior(self, layout: Tensor) -> Tensor:
        major = layout[:, 0]
        minor = layout[:, 1]
        endpoint = layout[:, 2].abs()
        grid_flag = layout[:, 3]
        center_band = torch.exp(-((major / 0.38).square() + (minor / 0.30).square()))
        axis_band = torch.exp(-(minor / 0.24).square()) * (0.35 + 0.65 * grid_flag)
        fg = 1.6 * center_band + 0.9 * axis_band - 0.35 * endpoint
        boundary_band = torch.sigmoid((minor.abs() - 0.18) * 10.0)
        bd = 1.6 * boundary_band + 0.45 * grid_flag - 0.25 * endpoint
        bg = 1.1 * endpoint + 0.75 * major.abs() + 0.55 * minor.abs() - 0.30 * axis_band
        prior = torch.stack([fg, bd, bg], dim=-1)
        prior = prior - prior.mean(dim=-1, keepdim=True)
        return prior * self.role_bias_scale

    def _kernel(self, src_layout: Tensor, dst_layout: Tensor) -> Tensor:
        dm = src_layout[:, 0].unsqueeze(0) - dst_layout[:, 0].unsqueeze(1)
        dn = src_layout[:, 1].unsqueeze(0) - dst_layout[:, 1].unsqueeze(1)
        sigma_m = max(self.kernel_sigma_major, 1e-4)
        sigma_n = max(self.kernel_sigma_minor, 1e-4)
        return torch.exp(-0.5 * ((dm / sigma_m).square() + (dn / sigma_n).square()))

    def forward(self, token_feat: Tensor, layout: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        n_obj, num_tokens, dim = token_feat.shape
        if n_obj == 0 or num_tokens == 0:
            zero = token_feat.sum() * 0
            return token_feat, dict(
                slot_fg_mean=zero,
                slot_bd_mean=zero,
                slot_bg_mean=zero,
                slot_entropy=zero,
                slot_bg_dominance=zero,
                slot_residual_norm=zero,
                object_slot_fg_mean=zero,
                object_slot_bd_mean=zero,
                object_slot_bg_mean=zero,
                object_slot_entropy=zero,
                object_slot_fg_bg_contrast=zero,
                object_slot_boundary_contrast=zero,
                object_slot_boundary_peakiness=zero,
                object_slot_axis_alignment=zero,
                object_slot_token_shift=zero,
                object_slot_quality=token_feat.new_zeros((0,)),
                object_slot_quality_mean=zero,
                object_slot_fg_purity=token_feat.new_zeros((0,)),
                object_slot_fg_purity_mean=zero,
                object_slot_bd_reliability=token_feat.new_zeros((0,)),
                object_slot_bd_reliability_mean=zero,
                object_slot_fg_bg_contrast_vec=token_feat.new_zeros((0,)),
                object_slot_bd_bg_contrast_vec=token_feat.new_zeros((0,)),
                object_slot_purify_gate=zero,
                object_slot_purify_delta=zero,
                object_slot_prior_adapt=zero,
                object_slot_center_fg=zero,
                object_slot_boundary_bd=zero,
                object_slot_endpoint_bg=zero,
                object_slot_fg_boundary_gap=zero,
                object_slot_bd_axis_gap=zero,
                object_slot_adaptive_gate=zero,
                object_slot_adaptive_delta=zero)

        src_layout = layout[:num_tokens]
        prior = self._role_prior(src_layout).to(device=token_feat.device, dtype=token_feat.dtype)
        feature_role_logits = self.feature_role_head(token_feat)
        adaptive_logits = self.adaptive_prior_scale * feature_role_logits
        full_prior = prior.unsqueeze(0) + adaptive_logits
        init_w = F.softmax(full_prior.mean(dim=0).transpose(0, 1), dim=-1)
        slots = torch.einsum('kt,ntd->nkd', init_w, token_feat)
        slots = slots + self.role_embed.to(dtype=token_feat.dtype).unsqueeze(0)
        k = self.to_k(token_feat)
        v = self.to_v(token_feat)
        scale = float(dim) ** -0.5
        attn = token_feat.new_zeros((n_obj, num_tokens, 3))
        for _ in range(max(self.num_iters, 1)):
            q = self.to_q(slots)
            logits = torch.einsum('nkd,ntd->ntk', q, k) * scale + full_prior
            attn = F.softmax(logits, dim=-1)
            attn_norm = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
            updates = torch.einsum('ntk,ntd->nkd', attn_norm, v)
            slots_prev = slots
            slots = self.gru(updates.reshape(-1, dim), slots_prev.reshape(-1, dim)).view(n_obj, 3, dim)
            slots = slots + self.slot_mlp(slots)

        fg_m = attn[..., 0]
        bd_m = attn[..., 1]
        bg_m = attn[..., 2]
        base_kernel = self._kernel(src_layout, src_layout).to(dtype=token_feat.dtype)
        major = src_layout[:, 0]
        minor = src_layout[:, 1]
        grid_flag = src_layout[:, 3]
        endpoint = src_layout[:, 2].abs()
        # Each output token chooses the most meaningful role. Center and axis
        # tokens use foreground; off-axis grid tokens use boundary; endpoints
        # mix foreground with background context to keep long-axis extent cues.
        dst_is_axis = minor.abs() < 1e-6
        dst_is_boundary = (minor.abs() >= 1e-6) & (grid_flag > 0.5)
        dst_is_endpoint = endpoint > 0.5
        role_weights = []
        is_boundary_list = dst_is_boundary.detach().cpu().tolist()
        is_endpoint_list = dst_is_endpoint.detach().cpu().tolist()
        is_axis_list = dst_is_axis.detach().cpu().tolist()
        for j in range(num_tokens):
            if is_boundary_list[j]:
                side = torch.exp(-((minor - minor[j]).abs() / 0.28).square())
                role = bd_m * side.unsqueeze(0) + 0.20 * fg_m + self.eps_keep
            elif is_endpoint_list[j]:
                role = 0.65 * fg_m + 0.25 * bg_m + self.eps_keep
            elif is_axis_list[j]:
                role = fg_m + 0.15 * bd_m + self.eps_keep
            else:
                role = fg_m + self.eps_keep
            role_weights.append(role)
        role_weights = torch.stack(role_weights, dim=1)  # [N, T_dst, T_src]
        weights = role_weights * base_kernel.unsqueeze(0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        guided = torch.einsum('nts,nsd->ntd', weights, token_feat)

        z_fg = slots[:, 0].unsqueeze(1).expand(-1, num_tokens, -1)
        z_bd = slots[:, 1].unsqueeze(1).expand(-1, num_tokens, -1)
        z_bg = slots[:, 2].unsqueeze(1).expand(-1, num_tokens, -1)
        context_delta = self.context_proj(torch.cat([guided - token_feat, z_fg - z_bg, z_bd - z_bg, guided], dim=-1))
        slot_delta = self.blend * (guided - token_feat) + context_delta
        adaptive_gate = token_feat.new_ones((n_obj, num_tokens, 1))
        if self.adaptive_residual_gate:
            gate_in = torch.cat([token_feat, guided - token_feat, z_fg - z_bg, z_bd - z_bg], dim=-1)
            adaptive_gate = torch.sigmoid(self.adaptive_gate_head(gate_in))
            slot_delta = slot_delta * (self.adaptive_residual_scale * adaptive_gate)
        if self.role_aware_reconstruction:
            constructed = token_feat + slot_delta
        else:
            # Keep role attention/statistics alive, but remove the SLOT
            # residual that reconstructs the ordered SAT token sequence.
            constructed = token_feat
        fg_bg_gate = torch.sigmoid(
            self.fg_bg_temperature * (fg_m - bg_m)).unsqueeze(-1)
        purify_delta = self.purify_proj(torch.cat([
            token_feat,
            guided,
            fg_bg_gate * token_feat,
            z_fg - z_bg,
            z_bd - z_bg,
            guided - token_feat,
        ], dim=-1))
        if self.purify_tokens and self.role_aware_reconstruction:
            constructed = constructed + self.purify_scale * purify_delta

        entropy = -(attn * attn.clamp(min=1e-6).log()).sum(dim=-1).mean()
        boundary_mask = dst_is_boundary.to(token_feat.dtype).view(1, -1)
        axis_mask = dst_is_axis.to(token_feat.dtype).view(1, -1)
        center_mask = ((major.abs() < 1e-6) & (minor.abs() < 1e-6)).to(token_feat.dtype).view(1, -1)
        endpoint_mask = dst_is_endpoint.to(token_feat.dtype).view(1, -1)
        boundary_peak = (bd_m * boundary_mask).sum(dim=1) / boundary_mask.sum().clamp(min=1.0)
        axis_align = (fg_m * axis_mask).sum(dim=1) / axis_mask.sum().clamp(min=1.0)
        center_fg = (fg_m * center_mask).sum(dim=1) / center_mask.sum().clamp(min=1.0)
        boundary_bd = (bd_m * boundary_mask).sum(dim=1) / boundary_mask.sum().clamp(min=1.0)
        endpoint_bg = (bg_m * endpoint_mask).sum(dim=1) / endpoint_mask.sum().clamp(min=1.0)
        fg_boundary_gap = center_fg - (fg_m * boundary_mask).sum(dim=1) / boundary_mask.sum().clamp(min=1.0)
        bd_axis_gap = boundary_bd - (bd_m * axis_mask).sum(dim=1) / axis_mask.sum().clamp(min=1.0)
        fg_pool = torch.einsum('nt,ntd->nd', fg_m / fg_m.sum(dim=1, keepdim=True).clamp(min=1e-6), token_feat)
        bd_pool = torch.einsum('nt,ntd->nd', bd_m / bd_m.sum(dim=1, keepdim=True).clamp(min=1e-6), token_feat)
        bg_pool = torch.einsum('nt,ntd->nd', bg_m / bg_m.sum(dim=1, keepdim=True).clamp(min=1e-6), token_feat)
        fg_bg_contrast_vec = (fg_pool - bg_pool).norm(dim=-1)
        bd_bg_contrast_vec = (bd_pool - bg_pool).norm(dim=-1)
        fg_bg_contrast = fg_bg_contrast_vec.mean()
        bd_bg_contrast = bd_bg_contrast_vec.mean()
        token_shift = (constructed - token_feat).detach().norm(dim=-1).mean()
        adaptive_delta_norm = slot_delta.detach().norm(dim=-1).mean()
        adaptive_gate_mean = adaptive_gate.detach().mean()
        purify_delta_norm = purify_delta.detach().norm(dim=-1).mean()
        purify_gate_mean = fg_bg_gate.detach().mean()
        quality_in = torch.cat([
            fg_pool, bd_pool, bg_pool, fg_pool - bg_pool, bd_pool - bg_pool
        ], dim=-1)
        fg_purity_in = torch.cat([
            fg_pool, bg_pool, bd_pool, fg_pool - bg_pool, fg_pool - bd_pool
        ], dim=-1)
        bd_reliability_in = torch.cat([
            bd_pool, fg_pool, bg_pool, bd_pool - bg_pool, bd_pool - fg_pool
        ], dim=-1)
        object_quality = torch.sigmoid(self.quality_scale * self.quality_head(quality_in).squeeze(-1))
        fg_purity = torch.sigmoid(self.quality_scale * self.fg_purity_head(fg_purity_in).squeeze(-1))
        bd_reliability = torch.sigmoid(
            self.quality_scale * self.bd_reliability_head(bd_reliability_in).squeeze(-1))
        prior_adapt = adaptive_logits.detach().abs().mean()
        stats = dict(
            slot_fg_mean=fg_m.mean().detach(),
            slot_bd_mean=bd_m.mean().detach(),
            slot_bg_mean=bg_m.mean().detach(),
            slot_entropy=entropy.detach(),
            slot_bg_dominance=(bg_m > fg_m).to(token_feat.dtype).mean().detach(),
            slot_residual_norm=token_shift,
            object_slot_fg_mean=fg_m.mean().detach(),
            object_slot_bd_mean=bd_m.mean().detach(),
            object_slot_bg_mean=bg_m.mean().detach(),
            object_slot_entropy=entropy.detach(),
            object_slot_fg_bg_contrast=fg_bg_contrast.detach(),
            object_slot_boundary_contrast=bd_bg_contrast.detach(),
            object_slot_fg_bg_contrast_vec=fg_bg_contrast_vec,
            object_slot_bd_bg_contrast_vec=bd_bg_contrast_vec,
            object_slot_boundary_peakiness=boundary_peak.mean().detach(),
            object_slot_axis_alignment=axis_align.mean().detach(),
            object_slot_token_shift=token_shift,
            object_slot_quality=object_quality,
            object_slot_quality_mean=object_quality.detach().mean(),
            object_slot_fg_purity=fg_purity,
            object_slot_fg_purity_mean=fg_purity.detach().mean(),
            object_slot_bd_reliability=bd_reliability,
            object_slot_bd_reliability_mean=bd_reliability.detach().mean(),
            object_slot_purify_gate=purify_gate_mean,
            object_slot_purify_delta=purify_delta_norm,
            object_slot_prior_adapt=prior_adapt,
            object_slot_center_fg=center_fg.mean().detach(),
            object_slot_boundary_bd=boundary_bd.mean().detach(),
            object_slot_endpoint_bg=endpoint_bg.mean().detach(),
            object_slot_fg_boundary_gap=fg_boundary_gap.mean().detach(),
            object_slot_bd_axis_gap=bd_axis_gap.mean().detach(),
            object_slot_adaptive_gate=adaptive_gate_mean,
            object_slot_adaptive_delta=adaptive_delta_norm)
        return constructed, stats


class RegionObjectSlotAxisTokenizer(nn.Module):
    """Region-level object slot decomposition for SAT token construction.

    It decomposes a dense local region into foreground, boundary and background
    slots, then reconstructs the ordered sparse SAT tokens from that region.
    SLOT explains local object evidence, while SAT keeps the ordered axis
    geometry and final detection coupling.
    """

    def __init__(self,
                 embed_dims: int,
                 num_iters: int = 2,
                 blend: float = 0.10,
                 role_bias_scale: float = 1.25,
                 kernel_sigma_major: float = 0.30,
                 kernel_sigma_minor: float = 0.35,
                 eps_keep: float = 0.10,
                 adaptive_prior_scale: float = 0.30,
                 quality_scale: float = 1.0,
                 safe_residual: bool = False,
                 max_residual: float = 0.25,
                 weak_role_loss: bool = False,
                 bidirectional: bool = False,
                 boundary_contrast: bool = False,
                 object_routing: bool = False,
                 route_scale: float = 0.08,
                 route_boundary_scale: float = 1.35,
                 route_axis_scale: float = 0.45,
                 route_center_scale: float = 0.10,
                 route_bg_suppress: float = 0.35,
                 assignment: bool = False,
                 assignment_scale: float = 0.16,
                 assignment_bd_weight: float = 0.75,
                 assignment_bg_weight: float = 0.35,
                 assignment_floor: float = 0.90,
                 assignment_temperature: float = 3.0,
                 assignment_residual_scale: float = 0.20,
                 role_aware_reconstruction: bool = True) -> None:
        super().__init__()
        self.embed_dims = int(embed_dims)
        self.num_iters = int(num_iters)
        self.blend = float(blend)
        self.role_bias_scale = float(role_bias_scale)
        self.kernel_sigma_major = float(kernel_sigma_major)
        self.kernel_sigma_minor = float(kernel_sigma_minor)
        self.eps_keep = float(eps_keep)
        self.adaptive_prior_scale = float(adaptive_prior_scale)
        self.quality_scale = float(quality_scale)
        self.safe_residual = bool(safe_residual)
        self.max_residual = float(max_residual)
        self.weak_role_loss = bool(weak_role_loss)
        self.bidirectional = bool(bidirectional)
        self.boundary_contrast = bool(boundary_contrast)
        self.object_routing = bool(object_routing)
        self.route_scale = float(route_scale)
        self.route_boundary_scale = float(route_boundary_scale)
        self.route_axis_scale = float(route_axis_scale)
        self.route_center_scale = float(route_center_scale)
        self.route_bg_suppress = float(route_bg_suppress)
        self.assignment = bool(assignment)
        self.assignment_scale = float(assignment_scale)
        self.assignment_bd_weight = float(assignment_bd_weight)
        self.assignment_bg_weight = float(assignment_bg_weight)
        self.assignment_floor = float(assignment_floor)
        self.assignment_temperature = float(assignment_temperature)
        self.assignment_residual_scale = float(assignment_residual_scale)
        self.role_aware_reconstruction = bool(role_aware_reconstruction)
        self.role_embed = nn.Parameter(torch.zeros(3, embed_dims))
        self.to_q = nn.Linear(embed_dims, embed_dims, bias=False)
        self.to_k = nn.Linear(embed_dims, embed_dims, bias=False)
        self.to_v = nn.Linear(embed_dims, embed_dims, bias=False)
        self.gru = nn.GRUCell(embed_dims, embed_dims)
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims * 2),
            nn.GELU(), nn.Linear(embed_dims * 2, embed_dims))
        self.feature_role_head = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 3))
        self.context_proj = nn.Sequential(
            nn.LayerNorm(embed_dims * 5), nn.Linear(embed_dims * 5, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, embed_dims))
        self.quality_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 5), nn.Linear(embed_dims * 5, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.fg_purity_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 5), nn.Linear(embed_dims * 5, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.bd_reliability_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 5), nn.Linear(embed_dims * 5, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.sat_to_role = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 3))
        self.boundary_proj = nn.Sequential(
            nn.LayerNorm(embed_dims * 3), nn.Linear(embed_dims * 3, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, embed_dims))
        self.object_route_proj = nn.Sequential(
            nn.LayerNorm(embed_dims * 7), nn.Linear(embed_dims * 7, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, embed_dims))
        self.assignment_residual_head = nn.Sequential(
            nn.LayerNorm(embed_dims * 7), nn.Linear(embed_dims * 7, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        nn.init.zeros_(self.sat_to_role[-1].weight)
        nn.init.zeros_(self.sat_to_role[-1].bias)
        nn.init.zeros_(self.boundary_proj[-1].weight)
        nn.init.zeros_(self.boundary_proj[-1].bias)
        nn.init.zeros_(self.object_route_proj[-1].weight)
        nn.init.zeros_(self.object_route_proj[-1].bias)
        nn.init.zeros_(self.assignment_residual_head[-1].weight)
        nn.init.zeros_(self.assignment_residual_head[-1].bias)
        nn.init.trunc_normal_(self.role_embed, std=0.02)
        nn.init.zeros_(self.feature_role_head[-1].weight)
        nn.init.zeros_(self.feature_role_head[-1].bias)
        nn.init.zeros_(self.context_proj[-1].weight)
        nn.init.zeros_(self.context_proj[-1].bias)
        nn.init.zeros_(self.quality_head[-1].weight)
        nn.init.zeros_(self.quality_head[-1].bias)
        nn.init.zeros_(self.fg_purity_head[-1].weight)
        nn.init.zeros_(self.fg_purity_head[-1].bias)
        nn.init.zeros_(self.bd_reliability_head[-1].weight)
        nn.init.zeros_(self.bd_reliability_head[-1].bias)

    def _zero_stats(self, x: Tensor) -> Dict[str, Tensor]:
        zero = x.sum() * 0
        return dict(
            region_slot_fg_mean=zero,
            region_slot_bd_mean=zero,
            region_slot_bg_mean=zero,
            region_slot_entropy=zero,
            region_slot_fg_bg_contrast=zero,
            region_slot_bd_bg_contrast=zero,
            region_slot_center_fg=zero,
            region_slot_boundary_bd=zero,
            region_slot_outer_bg=zero,
            region_slot_fg_inner_gap=zero,
            region_slot_bg_outer_gap=zero,
            region_slot_bd_ring_gap=zero,
            region_slot_role_separation=zero,
            region_slot_confidence=zero,
            region_slot_prior_adapt=zero,
            region_slot_token_shift=zero,
            region_slot_raw_token_shift=zero,
            region_slot_role_loss=zero,
            region_slot_bidirectional_delta=zero,
            region_slot_boundary_delta=zero,
            region_slot_route_fg=zero,
            region_slot_route_bd=zero,
            region_slot_route_bg=zero,
            region_slot_route_gate=zero,
            region_slot_route_objectness=zero,
            region_slot_route_delta=zero,
            region_slot_assignment_gate=zero,
            region_slot_assignment_min=zero,
            region_slot_assignment_max=zero,
            region_slot_assignment_entropy=zero,
            region_slot_assignment_fg=zero,
            region_slot_assignment_bd=zero,
            region_slot_assignment_bg=zero,
            region_slot_assignment_residual_abs=zero,
            region_slot_token_assignment_gate=x.new_zeros((0, 0)),
            region_slot_role_attn=x.new_zeros((0, 0, 3)),
            region_slot_quality=x.new_zeros((0,)),
            region_slot_quality_mean=zero,
            region_slot_fg_purity=x.new_zeros((0,)),
            region_slot_fg_purity_mean=zero,
            region_slot_bd_reliability=x.new_zeros((0,)),
            region_slot_bd_reliability_mean=zero,
            region_slot_fg_bg_contrast_vec=x.new_zeros((0,)),
            region_slot_bd_bg_contrast_vec=x.new_zeros((0,)),
            region_slot_oob=zero)

    def _role_prior(self, layout: Tensor) -> Tensor:
        major = layout[:, 0]
        minor = layout[:, 1]
        abs_major = major.abs()
        abs_minor = minor.abs()
        center_core = torch.exp(-((major / 0.30).square() + (minor / 0.24).square()))
        axis_band = torch.exp(-(minor / 0.22).square()) * (1.0 - (abs_major - 0.55).clamp(min=0))
        fg = 1.7 * center_core + 1.0 * axis_band - 0.35 * abs_major
        bd_band = torch.exp(-((abs_minor - 0.50) / 0.22).square()) * (1.0 - (abs_major / 0.85).square()).clamp(min=0)
        bd = 1.8 * bd_band + 0.35 * abs_major - 0.20 * center_core
        outer = torch.sigmoid((abs_major - 0.62) * 8.0) + torch.sigmoid((abs_minor - 0.62) * 8.0)
        bg = 1.1 * outer + 0.55 * abs_major + 0.45 * abs_minor - 0.30 * center_core
        prior = torch.stack([fg, bd, bg], dim=-1)
        prior = prior - prior.mean(dim=-1, keepdim=True)
        return prior * self.role_bias_scale

    def _kernel(self, dst_layout: Tensor, src_layout: Tensor) -> Tensor:
        dm = dst_layout[:, 0].unsqueeze(1) - src_layout[:, 0].unsqueeze(0)
        dn = dst_layout[:, 1].unsqueeze(1) - src_layout[:, 1].unsqueeze(0)
        sigma_m = max(self.kernel_sigma_major, 1e-4)
        sigma_n = max(self.kernel_sigma_minor, 1e-4)
        return torch.exp(-0.5 * ((dm / sigma_m).square() + (dn / sigma_n).square()))

    def forward(self, token_feat: Tensor, token_layout: Tensor,
                region_feat: Tensor, region_layout: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        n_obj, num_tokens, dim = token_feat.shape
        if n_obj == 0 or num_tokens == 0 or region_feat.numel() == 0:
            return token_feat, self._zero_stats(token_feat)

        prior = self._role_prior(region_layout).to(device=region_feat.device, dtype=region_feat.dtype)
        adaptive_logits = self.adaptive_prior_scale * self.feature_role_head(region_feat)
        bidirectional_delta = region_feat.sum(dim=-1) * 0
        if self.bidirectional:
            sat_condition = self.sat_to_role(token_feat.mean(dim=1))
            bidirectional_delta = sat_condition.detach().abs().mean(dim=-1)
            adaptive_logits = adaptive_logits + sat_condition.unsqueeze(1)
        full_prior = prior.unsqueeze(0) + adaptive_logits
        init_w = F.softmax(full_prior.mean(dim=0).transpose(0, 1), dim=-1)
        slots = torch.einsum('kr,nrd->nkd', init_w, region_feat)
        slots = slots + self.role_embed.to(dtype=region_feat.dtype).unsqueeze(0)
        k = self.to_k(region_feat)
        v = self.to_v(region_feat)
        scale = float(dim) ** -0.5
        attn = region_feat.new_zeros((n_obj, region_feat.size(1), 3))
        for _ in range(max(self.num_iters, 1)):
            q = self.to_q(slots)
            logits = torch.einsum('nkd,nrd->nrk', q, k) * scale + full_prior
            attn = F.softmax(logits, dim=-1)
            attn_norm = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
            updates = torch.einsum('nrk,nrd->nkd', attn_norm, v)
            slots_prev = slots
            slots = self.gru(updates.reshape(-1, dim), slots_prev.reshape(-1, dim)).view(n_obj, 3, dim)
            slots = slots + self.slot_mlp(slots)

        fg_m = attn[..., 0]
        bd_m = attn[..., 1]
        bg_m = attn[..., 2]
        base_kernel = self._kernel(token_layout[:num_tokens], region_layout).to(dtype=token_feat.dtype)
        t_minor = token_layout[:num_tokens, 1]
        t_endpoint = token_layout[:num_tokens, 2].abs()
        t_grid = token_layout[:num_tokens, 3]
        r_minor = region_layout[:, 1]
        role_weights = []
        for j in range(num_tokens):
            if (t_minor[j].abs() > 1e-6) and (t_grid[j] > 0.5):
                side = torch.exp(-((r_minor - t_minor[j]).abs() / 0.28).square())
                role = bd_m * side.unsqueeze(0) + 0.18 * fg_m + self.eps_keep
            elif t_endpoint[j] > 0.5:
                role = 0.58 * fg_m + 0.32 * bg_m + self.eps_keep
            elif t_minor[j].abs() < 1e-6:
                role = fg_m + 0.12 * bd_m + self.eps_keep
            else:
                role = fg_m + self.eps_keep
            role_weights.append(role)
        role_weights = torch.stack(role_weights, dim=1)
        weights = role_weights * base_kernel.unsqueeze(0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        guided = torch.einsum('ntr,nrd->ntd', weights, region_feat)

        z_fg = slots[:, 0].unsqueeze(1).expand(-1, num_tokens, -1)
        z_bd = slots[:, 1].unsqueeze(1).expand(-1, num_tokens, -1)
        z_bg = slots[:, 2].unsqueeze(1).expand(-1, num_tokens, -1)
        context_delta = self.context_proj(torch.cat([
            token_feat, guided, guided - token_feat, z_fg - z_bg, z_bd - z_bg
        ], dim=-1))
        raw_delta = self.blend * (guided - token_feat) + context_delta
        boundary_delta = token_feat.sum(dim=-1) * 0
        if self.boundary_contrast:
            boundary_mask = ((t_minor.abs() > 1e-6) & (token_layout[:num_tokens, 3] > 0.5)).to(token_feat.dtype)
            boundary_in = torch.cat([token_feat, guided, z_bd - z_bg], dim=-1)
            boundary_delta = self.boundary_proj(boundary_in) * boundary_mask.view(1, -1, 1)
            raw_delta = raw_delta + boundary_delta
        kernel_norm = base_kernel / base_kernel.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        token_fg_support = torch.einsum('tr,nr->nt', kernel_norm, fg_m)
        token_bd_support = torch.einsum('tr,nr->nt', kernel_norm, bd_m)
        token_bg_support = torch.einsum('tr,nr->nt', kernel_norm, bg_m)
        assignment_in = torch.cat([
            token_feat, guided, guided - token_feat,
            z_fg - z_bg, z_bd - z_bg,
            token_fg_support.unsqueeze(-1) * token_feat,
            token_bd_support.unsqueeze(-1) * token_feat,
        ], dim=-1)
        assignment_residual = self.assignment_residual_head(
            assignment_in).squeeze(-1)
        route_delta = token_feat.sum(dim=-1, keepdim=True) * 0
        route_gate = token_fg_support.new_zeros(token_fg_support.shape)
        route_objectness = token_fg_support + 0.55 * token_bd_support - self.route_bg_suppress * token_bg_support
        t_major = token_layout[:num_tokens, 0]
        center_token = ((t_major.abs() < 1e-6) & (t_minor.abs() < 1e-6) & (t_grid < 0.5)).to(token_feat.dtype)
        axis_token = ((t_minor.abs() < 1e-6) & (t_grid > 0.5)).to(token_feat.dtype)
        boundary_token = ((t_minor.abs() > 1e-6) & (t_grid > 0.5)).to(token_feat.dtype)
        endpoint_token = (t_endpoint > 0.5).to(token_feat.dtype)
        assign_score = (
            (center_token + axis_token + endpoint_token).view(1, -1) *
            (token_fg_support + 0.25 * token_bd_support - self.assignment_bg_weight * token_bg_support) +
            boundary_token.view(1, -1) *
            (self.assignment_bd_weight * token_bd_support + 0.35 * token_fg_support -
             self.assignment_bg_weight * token_bg_support))
        assign_score = assign_score - assign_score.mean(dim=1, keepdim=True)
        assign_score = assign_score + self.assignment_residual_scale * torch.tanh(
            assignment_residual)
        assign_raw = torch.sigmoid(max(self.assignment_temperature, 1e-6) * assign_score)
        if self.assignment:
            gate_low = min(max(self.assignment_floor, 0.0), 1.0)
            gate_high = 2.0 - gate_low
            token_assignment_gate = (1.0 + self.assignment_scale * (2.0 * assign_raw - 1.0)).clamp(
                min=gate_low, max=gate_high)
        else:
            token_assignment_gate = torch.ones_like(assign_raw)
        assign_prob = token_assignment_gate / token_assignment_gate.sum(dim=1, keepdim=True).clamp(min=1e-6)
        assign_entropy = -(assign_prob * assign_prob.clamp(min=1e-6).log()).sum(dim=1).mean()
        if self.object_routing:
            layout_gate = (
                self.route_center_scale * center_token +
                self.route_axis_scale * axis_token +
                self.route_boundary_scale * boundary_token +
                0.30 * endpoint_token).view(1, -1)
            route_gate = layout_gate * torch.sigmoid(3.0 * route_objectness)
            route_in = torch.cat([
                token_feat, guided, guided - token_feat,
                z_fg - z_bg, z_bd - z_bg,
                token_fg_support.unsqueeze(-1) * token_feat,
                token_bd_support.unsqueeze(-1) * token_feat,
            ], dim=-1)
            route_delta = self.object_route_proj(route_in) * route_gate.unsqueeze(-1)
            raw_delta = raw_delta + self.route_scale * route_delta
        raw_shift = raw_delta.detach().norm(dim=-1).mean()
        if self.safe_residual:
            raw_norm = raw_delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            bounded_scale = self.max_residual * torch.tanh(raw_norm / max(self.max_residual, 1e-6))
            delta = raw_delta / raw_norm * bounded_scale
        else:
            delta = raw_delta
        if self.role_aware_reconstruction:
            constructed = token_feat + delta
        else:
            # Preserve Region-SLOT role decomposition and assignment signals,
            # while disabling its direct token reconstruction path.
            constructed = token_feat

        entropy = -(attn * attn.clamp(min=1e-6).log()).sum(dim=-1).mean()
        r_major = region_layout[:, 0]
        r_abs_minor = region_layout[:, 1].abs()
        center_mask = ((r_major.abs() < 0.18) & (r_abs_minor < 0.18)).to(region_feat.dtype).view(1, -1)
        boundary_mask = ((r_abs_minor > 0.38) & (r_abs_minor < 0.72) & (r_major.abs() < 0.70)).to(region_feat.dtype).view(1, -1)
        outer_mask = ((r_major.abs() > 0.62) | (r_abs_minor > 0.62)).to(region_feat.dtype).view(1, -1)
        center_fg = (fg_m * center_mask).sum(dim=1) / center_mask.sum().clamp(min=1.0)
        boundary_bd = (bd_m * boundary_mask).sum(dim=1) / boundary_mask.sum().clamp(min=1.0)
        outer_bg = (bg_m * outer_mask).sum(dim=1) / outer_mask.sum().clamp(min=1.0)
        center_bg = (bg_m * center_mask).sum(dim=1) / center_mask.sum().clamp(min=1.0)
        boundary_fg = (fg_m * boundary_mask).sum(dim=1) / boundary_mask.sum().clamp(min=1.0)
        center_bd = (bd_m * center_mask).sum(dim=1) / center_mask.sum().clamp(min=1.0)
        fg_pool = torch.einsum('nr,nrd->nd', fg_m / fg_m.sum(dim=1, keepdim=True).clamp(min=1e-6), region_feat)
        bd_pool = torch.einsum('nr,nrd->nd', bd_m / bd_m.sum(dim=1, keepdim=True).clamp(min=1e-6), region_feat)
        bg_pool = torch.einsum('nr,nrd->nd', bg_m / bg_m.sum(dim=1, keepdim=True).clamp(min=1e-6), region_feat)
        fg_bg_contrast_vec = (fg_pool - bg_pool).norm(dim=-1)
        bd_bg_contrast_vec = (bd_pool - bg_pool).norm(dim=-1)
        quality_in = torch.cat([fg_pool, bd_pool, bg_pool, fg_pool - bg_pool, bd_pool - bg_pool], dim=-1)
        fg_purity_in = torch.cat([fg_pool, bg_pool, bd_pool, fg_pool - bg_pool, fg_pool - bd_pool], dim=-1)
        bd_reliability_in = torch.cat([bd_pool, fg_pool, bg_pool, bd_pool - bg_pool, bd_pool - fg_pool], dim=-1)
        region_quality = torch.sigmoid(self.quality_scale * self.quality_head(quality_in).squeeze(-1))
        fg_purity = torch.sigmoid(self.quality_scale * self.fg_purity_head(fg_purity_in).squeeze(-1))
        bd_reliability = torch.sigmoid(self.quality_scale * self.bd_reliability_head(bd_reliability_in).squeeze(-1))
        role_sep = ((slots[:, 0] - slots[:, 2]).norm(dim=-1) +
                    (slots[:, 1] - slots[:, 2]).norm(dim=-1) +
                    (slots[:, 0] - slots[:, 1]).norm(dim=-1)) / 3.0
        role_target = F.softmax(prior, dim=-1).unsqueeze(0).expand(n_obj, -1, -1)
        role_loss = -(role_target.detach() * attn.clamp(min=1e-6).log()).sum(dim=-1).mean()
        stats = dict(
            region_slot_fg_mean=fg_m.mean().detach(),
            region_slot_bd_mean=bd_m.mean().detach(),
            region_slot_bg_mean=bg_m.mean().detach(),
            region_slot_entropy=entropy.detach(),
            region_slot_fg_bg_contrast=fg_bg_contrast_vec.detach().mean(),
            region_slot_bd_bg_contrast=bd_bg_contrast_vec.detach().mean(),
            region_slot_center_fg=center_fg.detach().mean(),
            region_slot_boundary_bd=boundary_bd.detach().mean(),
            region_slot_outer_bg=outer_bg.detach().mean(),
            region_slot_fg_inner_gap=(center_fg - boundary_fg).detach().mean(),
            region_slot_bg_outer_gap=(outer_bg - center_bg).detach().mean(),
            region_slot_bd_ring_gap=(boundary_bd - center_bd).detach().mean(),
            region_slot_role_separation=role_sep.detach().mean(),
            region_slot_confidence=attn.detach().max(dim=-1).values.mean(),
            region_slot_prior_adapt=adaptive_logits.detach().abs().mean(),
            region_slot_token_shift=(constructed - token_feat).detach().norm(dim=-1).mean(),
            region_slot_raw_token_shift=raw_shift,
            region_slot_role_loss=role_loss if self.weak_role_loss else role_loss.detach() * 0,
            region_slot_bidirectional_delta=bidirectional_delta.detach().mean(),
            region_slot_boundary_delta=boundary_delta.detach().norm(dim=-1).mean(),
            region_slot_route_fg=token_fg_support.detach().mean(),
            region_slot_route_bd=token_bd_support.detach().mean(),
            region_slot_route_bg=token_bg_support.detach().mean(),
            region_slot_route_gate=route_gate.detach().mean(),
            region_slot_route_objectness=route_objectness.detach().mean(),
            region_slot_route_delta=route_delta.detach().norm(dim=-1).mean(),
            region_slot_assignment_gate=token_assignment_gate.detach().mean(),
            region_slot_assignment_min=token_assignment_gate.detach().min(),
            region_slot_assignment_max=token_assignment_gate.detach().max(),
            region_slot_assignment_entropy=assign_entropy.detach(),
            region_slot_assignment_fg=token_fg_support.detach().mean(),
            region_slot_assignment_bd=token_bd_support.detach().mean(),
            region_slot_assignment_bg=token_bg_support.detach().mean(),
            region_slot_assignment_residual_abs=assignment_residual.detach().abs().mean(),
            # Keep this tensor attached: SAT must backpropagate its geometry
            # losses into the Region-SLOT assignment residual head.
            region_slot_token_assignment_gate=token_assignment_gate,
            # Debug/visualization tensor: per-region FG/BD/BG role probabilities.
            region_slot_role_attn=attn.detach(),
            region_slot_quality=region_quality,
            region_slot_quality_mean=region_quality.detach().mean(),
            region_slot_fg_purity=fg_purity,
            region_slot_fg_purity_mean=fg_purity.detach().mean(),
            region_slot_bd_reliability=bd_reliability,
            region_slot_bd_reliability_mean=bd_reliability.detach().mean(),
            region_slot_fg_bg_contrast_vec=fg_bg_contrast_vec,
            region_slot_bd_bg_contrast_vec=bd_bg_contrast_vec,
            region_slot_oob=token_feat.sum() * 0)
        return constructed, stats


class SegmentedAxisTokenTransformer(nn.Module):
    """Segmented axis token transformer for training-time angle structure.

    The module samples ordered tokens along the major axis and bilateral
    minor-axis positions, then predicts segment-wise angle votes. The final
    axis angle is the differentiable circular weighted mean of those votes.
    """

    def __init__(self,
                 in_channels: int,
                 embed_dims: int = 128,
                 num_heads: int = 4,
                 num_layers: int = 2,
                 num_segments: int = 5,
                 num_minor_samples: int = 3,
                 major_extent: float = 0.4,
                 minor_extent: float = 0.5,
                 dropout: float = 0.0,
                 segment_dropout: float = 0.0,
                 max_angle_residual: float = math.pi / 4,
                 max_center_delta: float = 0.25,
                 max_log_wh_delta: float = 0.5,
                 max_boundary_delta: float = 0.5,
                 use_boundary_refine: bool = False,
                 zero_init_refine_heads: bool = False,
                 use_segment_gate: bool = False,
                 segment_gate_floor: float = 0.05,
                 segment_gate_temperature: float = 1.0,
                 use_role_slots: bool = False,
                 role_slot_iters: int = 2,
                 role_slot_residual_scale: float = 0.08,
                 role_slot_bias_scale: float = 1.0,
                 use_object_slots: bool = False,
                 object_slot_iters: int = 2,
                 object_slot_blend: float = 0.35,
                 object_slot_role_bias_scale: float = 1.2,
                 object_slot_kernel_sigma_major: float = 0.22,
                 object_slot_kernel_sigma_minor: float = 0.30,
                 object_slot_eps_keep: float = 0.08,
                 object_slot_adaptive_prior_scale: float = 0.6,
                 object_slot_quality_scale: float = 1.0,
                 object_slot_purify_tokens: bool = False,
                 object_slot_purify_scale: float = 0.08,
                 object_slot_fg_bg_temperature: float = 1.0,
                 object_slot_adaptive_residual_gate: bool = False,
                 object_slot_adaptive_residual_scale: float = 0.12,
                 object_slot_adaptive_residual_init: float = 0.35,
                 use_region_object_slots: bool = False,
                 region_slot_grid_size: int = 7,
                 region_slot_iters: int = 2,
                 region_slot_blend: float = 0.10,
                 region_slot_role_bias_scale: float = 1.25,
                 region_slot_kernel_sigma_major: float = 0.30,
                 region_slot_kernel_sigma_minor: float = 0.35,
                 region_slot_eps_keep: float = 0.10,
                 region_slot_adaptive_prior_scale: float = 0.30,
                 region_slot_quality_scale: float = 1.0,
                 region_slot_major_extent: float = 0.75,
                 region_slot_minor_extent: float = 0.80,
                 region_slot_safe_residual: bool = False,
                 region_slot_max_residual: float = 0.25,
                 region_slot_weak_role_loss: bool = False,
                 region_slot_bidirectional: bool = False,
                 region_slot_boundary_contrast: bool = False,
                 region_slot_object_routing: bool = False,
                 region_slot_route_scale: float = 0.08,
                 region_slot_route_boundary_scale: float = 1.35,
                 region_slot_route_axis_scale: float = 0.45,
                 region_slot_route_center_scale: float = 0.10,
                 region_slot_route_bg_suppress: float = 0.35,
                 region_slot_assignment: bool = False,
                 region_slot_assignment_scale: float = 0.16,
                 region_slot_assignment_bd_weight: float = 0.75,
                 region_slot_assignment_bg_weight: float = 0.35,
                 region_slot_assignment_floor: float = 0.90,
                 region_slot_assignment_temperature: float = 3.0,
                 region_slot_assignment_residual_scale: float = 0.20,
                 region_slot_assignment_logit_scale: float = 0.0,
                 region_slot_assignment_logit_clip: float = 1.5,
                 object_slot_role_aware_reconstruction: bool = True,
                 region_slot_role_aware_reconstruction: bool = True,
                 use_boundary_contrast: bool = False,
                 boundary_contrast_scale: float = 0.10,
                 use_reliability_gate: bool = False,
                 reliability_gate_min: float = 0.05,
                 reliability_gate_max: float = 0.65,
                 reliability_gate_init: float = 0.25,
                 use_token_router: bool = False,
                 token_router_scale: float = 0.10) -> None:
        super().__init__()
        assert num_segments >= 1
        assert num_minor_samples >= 1
        self.in_channels = int(in_channels)
        self.embed_dims = int(embed_dims)
        self.num_segments = int(num_segments)
        self.num_minor_samples = int(num_minor_samples)
        self.segment_dropout = float(segment_dropout)
        self.max_angle_residual = float(max_angle_residual)
        self.max_center_delta = float(max_center_delta)
        self.max_log_wh_delta = float(max_log_wh_delta)
        self.max_boundary_delta = float(max_boundary_delta)
        self.use_boundary_refine = bool(use_boundary_refine)
        self.zero_init_refine_heads = bool(zero_init_refine_heads)
        self.use_segment_gate = bool(use_segment_gate)
        self.segment_gate_floor = float(segment_gate_floor)
        self.segment_gate_temperature = float(segment_gate_temperature)
        self.use_role_slots = bool(use_role_slots)
        self.use_object_slots = bool(use_object_slots)
        self.use_region_object_slots = bool(use_region_object_slots)
        self.region_slot_grid_size = int(region_slot_grid_size)
        self.region_slot_major_extent = float(region_slot_major_extent)
        self.region_slot_minor_extent = float(region_slot_minor_extent)
        self.use_boundary_contrast = bool(use_boundary_contrast)
        self.boundary_contrast_scale = float(boundary_contrast_scale)
        self.region_slot_assignment_logit_scale = float(region_slot_assignment_logit_scale)
        self.region_slot_assignment_logit_clip = float(region_slot_assignment_logit_clip)
        self.use_reliability_gate = bool(use_reliability_gate)
        self.reliability_gate_min = float(reliability_gate_min)
        self.reliability_gate_max = float(reliability_gate_max)
        self.reliability_gate_init = float(reliability_gate_init)
        self.use_token_router = bool(use_token_router)
        self.token_router_scale = float(token_router_scale)

        self.register_buffer(
            'major_offsets',
            torch.linspace(-major_extent, major_extent, num_segments),
            persistent=False)
        self.register_buffer(
            'minor_offsets',
            torch.linspace(-minor_extent, minor_extent, num_minor_samples),
            persistent=False)

        # Tokens: center, endpoint-, endpoint+, segment/minor grid, error.
        self.num_base_tokens = 3
        self.num_grid_tokens = num_segments * num_minor_samples
        self.num_tokens = self.num_base_tokens + self.num_grid_tokens + 1
        self.error_token_index = self.num_tokens - 1
        self.segment_center_minor_index = num_minor_samples // 2

        self.input_proj = nn.Linear(in_channels, embed_dims)
        self.type_embed = nn.Embedding(6, embed_dims)
        self.geom_embed = nn.Sequential(
            nn.Linear(4, embed_dims), nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims))
        self.error_token = nn.Parameter(torch.zeros(1, 1, embed_dims))
        if self.use_object_slots:
            self.object_slot_tokenizer = ObjectCentricSlotAxisTokenizer(
                embed_dims,
                num_iters=object_slot_iters,
                blend=object_slot_blend,
                role_bias_scale=object_slot_role_bias_scale,
                kernel_sigma_major=object_slot_kernel_sigma_major,
                kernel_sigma_minor=object_slot_kernel_sigma_minor,
                eps_keep=object_slot_eps_keep,
                adaptive_prior_scale=object_slot_adaptive_prior_scale,
                quality_scale=object_slot_quality_scale,
                purify_tokens=object_slot_purify_tokens,
                purify_scale=object_slot_purify_scale,
                fg_bg_temperature=object_slot_fg_bg_temperature,
                adaptive_residual_gate=object_slot_adaptive_residual_gate,
                adaptive_residual_scale=object_slot_adaptive_residual_scale,
                adaptive_residual_init=object_slot_adaptive_residual_init,
                role_aware_reconstruction=object_slot_role_aware_reconstruction)
        else:
            self.object_slot_tokenizer = None
        if self.use_region_object_slots:
            self.region_slot_tokenizer = RegionObjectSlotAxisTokenizer(
                embed_dims,
                num_iters=region_slot_iters,
                blend=region_slot_blend,
                role_bias_scale=region_slot_role_bias_scale,
                kernel_sigma_major=region_slot_kernel_sigma_major,
                kernel_sigma_minor=region_slot_kernel_sigma_minor,
                eps_keep=region_slot_eps_keep,
                adaptive_prior_scale=region_slot_adaptive_prior_scale,
                quality_scale=region_slot_quality_scale,
                safe_residual=region_slot_safe_residual,
                max_residual=region_slot_max_residual,
                weak_role_loss=region_slot_weak_role_loss,
                bidirectional=region_slot_bidirectional,
                boundary_contrast=region_slot_boundary_contrast,
                object_routing=region_slot_object_routing,
                route_scale=region_slot_route_scale,
                route_boundary_scale=region_slot_route_boundary_scale,
                route_axis_scale=region_slot_route_axis_scale,
                route_center_scale=region_slot_route_center_scale,
                route_bg_suppress=region_slot_route_bg_suppress,
                assignment=region_slot_assignment,
                assignment_scale=region_slot_assignment_scale,
                assignment_bd_weight=region_slot_assignment_bd_weight,
                assignment_bg_weight=region_slot_assignment_bg_weight,
                assignment_floor=region_slot_assignment_floor,
                assignment_temperature=region_slot_assignment_temperature,
                assignment_residual_scale=region_slot_assignment_residual_scale,
                role_aware_reconstruction=region_slot_role_aware_reconstruction)
        else:
            self.region_slot_tokenizer = None
        if self.use_role_slots:
            self.role_slot_purifier = RoleGuidedSlotPurifier(
                embed_dims,
                num_iters=role_slot_iters,
                residual_scale=role_slot_residual_scale,
                role_bias_scale=role_slot_bias_scale)
        else:
            self.role_slot_purifier = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dims,
            nhead=num_heads,
            dim_feedforward=embed_dims * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.vote_head = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.weight_head = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.gate_head = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.quality_head = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.refine_head = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 4))
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(embed_dims), nn.Linear(embed_dims, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 2))
        self.boundary_contrast_proj = nn.Sequential(
            nn.LayerNorm(embed_dims * 6), nn.Linear(embed_dims * 6, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, embed_dims))
        self.reliability_gate_head = nn.Sequential(
            nn.LayerNorm(embed_dims + 9), nn.Linear(embed_dims + 9, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 1))
        self.token_router = nn.Sequential(
            nn.LayerNorm(embed_dims + 4), nn.Linear(embed_dims + 4, embed_dims),
            nn.GELU(), nn.Linear(embed_dims, 3))
        nn.init.trunc_normal_(self.error_token, std=0.02)
        nn.init.zeros_(self.boundary_contrast_proj[-1].weight)
        nn.init.zeros_(self.boundary_contrast_proj[-1].bias)
        nn.init.zeros_(self.reliability_gate_head[-1].weight)
        init = min(max(self.reliability_gate_init, 1e-4), 1 - 1e-4)
        nn.init.constant_(self.reliability_gate_head[-1].bias, math.log(init / (1 - init)))
        nn.init.zeros_(self.token_router[-1].weight)
        nn.init.zeros_(self.token_router[-1].bias)
        if self.zero_init_refine_heads:
            nn.init.zeros_(self.refine_head[-1].weight)
            nn.init.zeros_(self.refine_head[-1].bias)
            nn.init.zeros_(self.boundary_head[-1].weight)
            nn.init.zeros_(self.boundary_head[-1].bias)

    def _build_token_layout(self, device, dtype) -> Tuple[Tensor, Tensor]:
        coords = []
        types = []
        coords.append([0., 0., 0., 0.])      # center
        types.append(0)
        coords.append([-0.5, 0., -1., 0.])  # endpoint-
        types.append(1)
        coords.append([0.5, 0., 1., 0.])    # endpoint+
        types.append(2)
        for s in self.major_offsets.tolist():
            for r in self.minor_offsets.tolist():
                coords.append([s, r, 0., 1.])
                if abs(r) < 1e-6:
                    types.append(4)
                else:
                    types.append(3)
        coords.append([0., 0., 0., 0.])      # error token
        types.append(5)
        return (torch.tensor(coords, device=device, dtype=dtype),
                torch.tensor(types, device=device, dtype=torch.long))


    def _build_region_layout(self, device, dtype) -> Tensor:
        grid_size = max(int(self.region_slot_grid_size), 3)
        major_vals = torch.linspace(
            -self.region_slot_major_extent, self.region_slot_major_extent,
            grid_size, device=device, dtype=dtype)
        minor_vals = torch.linspace(
            -self.region_slot_minor_extent, self.region_slot_minor_extent,
            grid_size, device=device, dtype=dtype)
        coords = []
        for m in major_vals.tolist():
            for n in minor_vals.tolist():
                coords.append([m, n, 0., 1.])
        return torch.tensor(coords, device=device, dtype=dtype)

    def _zero_region_slot_stats(self, ref: Tensor) -> Dict[str, Tensor]:
        zero = ref.sum() * 0
        return dict(
            region_slot_fg_mean=zero,
            region_slot_bd_mean=zero,
            region_slot_bg_mean=zero,
            region_slot_entropy=zero,
            region_slot_fg_bg_contrast=zero,
            region_slot_bd_bg_contrast=zero,
            region_slot_center_fg=zero,
            region_slot_boundary_bd=zero,
            region_slot_outer_bg=zero,
            region_slot_fg_inner_gap=zero,
            region_slot_bg_outer_gap=zero,
            region_slot_bd_ring_gap=zero,
            region_slot_role_separation=zero,
            region_slot_confidence=zero,
            region_slot_prior_adapt=zero,
            region_slot_token_shift=zero,
            region_slot_raw_token_shift=zero,
            region_slot_role_loss=zero,
            region_slot_bidirectional_delta=zero,
            region_slot_boundary_delta=zero,
            region_slot_route_fg=zero,
            region_slot_route_bd=zero,
            region_slot_route_bg=zero,
            region_slot_route_gate=zero,
            region_slot_route_objectness=zero,
            region_slot_route_delta=zero,
            region_slot_assignment_gate=zero,
            region_slot_assignment_min=zero,
            region_slot_assignment_max=zero,
            region_slot_assignment_entropy=zero,
            region_slot_assignment_fg=zero,
            region_slot_assignment_bd=zero,
            region_slot_assignment_bg=zero,
            region_slot_token_assignment_gate=ref.new_zeros((0, 0)),
            region_slot_role_attn=ref.new_zeros((0, 0, 3)),
            region_slot_quality=ref.new_zeros((0,)),
            region_slot_quality_mean=zero,
            region_slot_fg_purity=ref.new_zeros((0,)),
            region_slot_fg_purity_mean=zero,
            region_slot_bd_reliability=ref.new_zeros((0,)),
            region_slot_bd_reliability_mean=zero,
            region_slot_fg_bg_contrast_vec=ref.new_zeros((0,)),
            region_slot_bd_bg_contrast_vec=ref.new_zeros((0,)),
            region_slot_oob=zero)

    def _sample_one_level(self, feat: Tensor, points: Tensor,
                          batch_inds: Tensor) -> Tensor:
        n, c, h, w = feat.shape
        num_objs = points.size(0)
        num_points = points.size(1) if points.dim() >= 2 else 0
        if points.numel() == 0:
            return feat.new_zeros((0, num_points, c))
        stride_x = 1024.0 / max(float(w), 1.0)
        stride_y = 1024.0 / max(float(h), 1.0)
        gx = points[..., 0] / stride_x
        gy = points[..., 1] / stride_y
        norm_x = gx / max(float(w - 1), 1.0) * 2 - 1
        norm_y = gy / max(float(h - 1), 1.0) * 2 - 1
        grid = torch.stack([norm_x, norm_y], dim=-1)
        sampled = feat.new_zeros((num_objs, num_points, c))
        for batch_idx in batch_inds.long().unique(sorted=True):
            mask = batch_inds.long() == batch_idx
            cur_grid = grid[mask].unsqueeze(0)
            cur = F.grid_sample(
                feat[batch_idx:batch_idx + 1], cur_grid, mode='bilinear',
                padding_mode='zeros', align_corners=True)
            sampled[mask] = cur.squeeze(0).permute(1, 2, 0)
        return sampled

    def forward(self,
                feats: Tuple[Tensor, ...],
                centers: Tensor,
                wh: Tensor,
                sampling_angles: Tensor,
                batch_inds: Tensor,
                level_inds: Tensor,
                active_segments: Optional[Tensor] = None,
                segment_dropout_weight: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """Forward.

        Args:
            feats: FPN features, each [B, C, H, W].
            centers: image-space centers, [N, 2].
            wh: image-space width/height, [N, 2].
            sampling_angles: teacher or detached predicted angle, [N].
            batch_inds: image index in concatenated H2RBox view batch, [N].
            level_inds: FPN level index, [N].
        """
        device, dtype = centers.device, centers.dtype
        n_obj = centers.size(0)
        if n_obj == 0:
            zero = centers.sum() * 0
            return dict(
                axis_angle=centers.new_zeros((0,)),
                segment_votes=centers.new_zeros((0, self.num_segments)),
                segment_weights=centers.new_zeros((0, self.num_segments)),
                axis_quality=centers.new_zeros((0,)),
                segment_gates=centers.new_zeros((0, self.num_segments)),
                center_delta=centers.new_zeros((0, 2)),
                log_wh_delta=centers.new_zeros((0, 2)),
                segment_boundary_delta=centers.new_zeros((0, self.num_segments, 2)),
                boundary_delta=centers.new_zeros((0, 2)),
                boundary_center_delta=centers.new_zeros((0,)),
                boundary_log_minor_delta=centers.new_zeros((0,)),
                vote_std=zero,
                effective_votes=zero,
                token_oob_ratio=zero,
                weight_entropy=zero,
                active_segments_mean=zero,
                segment_active_mask=centers.new_zeros((0, self.num_segments)),
                slot_fg_mean=zero,
                slot_bd_mean=zero,
                slot_bg_mean=zero,
                slot_entropy=zero,
                slot_bg_dominance=zero,
                slot_residual_norm=zero,
                object_slot_fg_mean=zero,
                object_slot_bd_mean=zero,
                object_slot_bg_mean=zero,
                object_slot_entropy=zero,
                object_slot_fg_bg_contrast=zero,
                object_slot_boundary_contrast=zero,
                object_slot_boundary_peakiness=zero,
                object_slot_axis_alignment=zero,
                object_slot_token_shift=zero,
                object_slot_quality=centers.new_zeros((0,)),
                object_slot_quality_mean=zero,
                object_slot_fg_purity=centers.new_zeros((0,)),
                object_slot_fg_purity_mean=zero,
                object_slot_bd_reliability=centers.new_zeros((0,)),
                object_slot_bd_reliability_mean=zero,
                object_slot_fg_bg_contrast_vec=centers.new_zeros((0,)),
                object_slot_bd_bg_contrast_vec=centers.new_zeros((0,)),
                reliability_gate_mean=zero,
                reliability_gate_min=zero,
                reliability_gate_max=zero,
                reliability_gate_entropy=zero,
                reliability_gate_slot_corr=zero,
                region_slot_segment_assignment=centers.new_zeros((0, self.num_segments)),
                region_slot_segment_assignment_mean=zero,
                region_slot_segment_assignment_min=zero,
                region_slot_segment_assignment_max=zero,
                object_slot_purify_gate=zero,
                object_slot_purify_delta=zero,
                object_slot_prior_adapt=zero,
                object_slot_center_fg=zero,
                object_slot_boundary_bd=zero,
                object_slot_endpoint_bg=zero,
                object_slot_fg_boundary_gap=zero,
                object_slot_bd_axis_gap=zero,
                object_slot_adaptive_gate=zero,
                object_slot_adaptive_delta=zero,
                **self._zero_region_slot_stats(centers))

        layout, token_types = self._build_token_layout(device, dtype)
        point_layout = layout[:-1]
        type_ids = token_types
        major = point_layout[:, 0]
        minor = point_layout[:, 1]

        cos_t = torch.cos(sampling_angles)
        sin_t = torch.sin(sampling_angles)
        u = torch.stack([cos_t, sin_t], dim=-1)
        v = torch.stack([-sin_t, cos_t], dim=-1)
        length = wh.max(dim=-1).values.clamp(min=1.0)
        width = wh.min(dim=-1).values.clamp(min=1.0)
        points = (centers[:, None, :] + major[None, :, None] * length[:, None, None] * u[:, None, :] +
                  minor[None, :, None] * width[:, None, None] * v[:, None, :])

        sampled = feats[0].new_zeros((n_obj, self.num_tokens - 1, self.in_channels))
        for lvl, feat in enumerate(feats):
            mask = level_inds.long() == lvl
            if mask.any():
                sampled[mask] = self._sample_one_level(feat, points[mask], batch_inds[mask])

        oob = ((points[..., 0] < 0) | (points[..., 0] > 1023) |
               (points[..., 1] < 0) | (points[..., 1] > 1023)).float().mean()

        token_feat = self.input_proj(sampled)
        if self.region_slot_tokenizer is not None:
            region_layout = self._build_region_layout(device, dtype)
            r_major = region_layout[:, 0]
            r_minor = region_layout[:, 1]
            region_points = (centers[:, None, :] +
                             r_major[None, :, None] * length[:, None, None] * u[:, None, :] +
                             r_minor[None, :, None] * width[:, None, None] * v[:, None, :])
            region_sampled = feats[0].new_zeros((n_obj, region_layout.size(0), self.in_channels))
            for lvl, feat in enumerate(feats):
                mask = level_inds.long() == lvl
                if mask.any():
                    region_sampled[mask] = self._sample_one_level(
                        feat, region_points[mask], batch_inds[mask])
            region_token_feat = self.input_proj(region_sampled)
            token_feat, region_slot_stats = self.region_slot_tokenizer(
                token_feat, point_layout, region_token_feat, region_layout)
            region_oob = ((region_points[..., 0] < 0) | (region_points[..., 0] > 1023) |
                          (region_points[..., 1] < 0) | (region_points[..., 1] > 1023)).float().mean()
            region_slot_stats['region_slot_oob'] = region_oob.detach()
        else:
            region_slot_stats = self._zero_region_slot_stats(token_feat)
        if self.object_slot_tokenizer is not None:
            token_feat, object_slot_stats = self.object_slot_tokenizer(token_feat, point_layout)
        else:
            zero = token_feat.sum() * 0
            object_slot_stats = dict(
                object_slot_fg_mean=zero,
                object_slot_bd_mean=zero,
                object_slot_bg_mean=zero,
                object_slot_entropy=zero,
                object_slot_fg_bg_contrast=zero,
                object_slot_boundary_contrast=zero,
                object_slot_boundary_peakiness=zero,
                object_slot_axis_alignment=zero,
                object_slot_token_shift=zero,
                object_slot_quality=token_feat.new_zeros((0,)),
                object_slot_quality_mean=zero,
                object_slot_fg_purity=token_feat.new_zeros((0,)),
                object_slot_fg_purity_mean=zero,
                object_slot_bd_reliability=token_feat.new_zeros((0,)),
                object_slot_bd_reliability_mean=zero,
                object_slot_fg_bg_contrast_vec=token_feat.new_zeros((0,)),
                object_slot_bd_bg_contrast_vec=token_feat.new_zeros((0,)),
                object_slot_purify_gate=zero,
                object_slot_purify_delta=zero,
                object_slot_prior_adapt=zero,
                object_slot_center_fg=zero,
                object_slot_boundary_bd=zero,
                object_slot_endpoint_bg=zero,
                object_slot_fg_boundary_gap=zero,
                object_slot_bd_axis_gap=zero,
                object_slot_adaptive_gate=zero,
                object_slot_adaptive_delta=zero)
        err = self.error_token.expand(n_obj, -1, -1).to(dtype=token_feat.dtype)
        token_feat = torch.cat([token_feat, err], dim=1)
        geom = self.geom_embed(layout).unsqueeze(0).to(dtype=token_feat.dtype)
        token_feat = token_feat + self.type_embed(type_ids).unsqueeze(0) + geom
        if self.role_slot_purifier is not None:
            token_feat, role_slot_stats = self.role_slot_purifier(token_feat, layout)
        else:
            zero = token_feat.sum() * 0
            role_slot_stats = dict(
                slot_fg_mean=zero,
                slot_bd_mean=zero,
                slot_bg_mean=zero,
                slot_entropy=zero,
                slot_bg_dominance=zero,
                slot_residual_norm=zero)
        if self.object_slot_tokenizer is not None:
            role_slot_stats.update(dict(
                slot_fg_mean=object_slot_stats['object_slot_fg_mean'],
                slot_bd_mean=object_slot_stats['object_slot_bd_mean'],
                slot_bg_mean=object_slot_stats['object_slot_bg_mean'],
                slot_entropy=object_slot_stats['object_slot_entropy'],
                slot_bg_dominance=(object_slot_stats['object_slot_bg_mean'] >
                                   object_slot_stats['object_slot_fg_mean']).to(token_feat.dtype),
                slot_residual_norm=object_slot_stats['object_slot_token_shift']))
        role_slot_stats.update(object_slot_stats)
        role_slot_stats.update(region_slot_stats)
        hidden = self.encoder(token_feat)

        grid_start = self.num_base_tokens
        seg_feats = []
        for i in range(self.num_segments):
            s = grid_start + i * self.num_minor_samples
            e = s + self.num_minor_samples
            seg_feats.append(hidden[:, s:e].mean(dim=1))
        seg_feats = torch.stack(seg_feats, dim=1)
        boundary_contrast_delta = seg_feats.new_zeros(seg_feats.shape)
        reliability_gate = seg_feats.new_ones((n_obj,))
        reliability_gate_raw = seg_feats.new_ones((n_obj,))
        if self.use_boundary_contrast and self.num_minor_samples >= 3:
            contrast_feats = []
            for i in range(self.num_segments):
                s = grid_start + i * self.num_minor_samples
                left = hidden[:, s]
                center_tok = hidden[:, s + self.segment_center_minor_index]
                right = hidden[:, s + self.num_minor_samples - 1]
                contrast_feats.append(torch.cat([
                    center_tok, left, right,
                    center_tok - left, center_tok - right, left - right
                ], dim=-1))
            contrast_feats = torch.stack(contrast_feats, dim=1)
            boundary_contrast_delta = self.boundary_contrast_proj(contrast_feats)
            if self.use_reliability_gate:
                aspect = wh.max(dim=-1).values / wh.min(dim=-1).values.clamp(min=1.0)
                layout_stats = torch.stack([
                    active_segments.float() / max(float(self.num_segments), 1.0),
                    aspect.log().clamp(min=0.0, max=4.0) / 4.0,
                    wh.max(dim=-1).values / 1024.0,
                    wh.min(dim=-1).values / 1024.0,
                ], dim=-1).to(device=seg_feats.device, dtype=seg_feats.dtype)
                object_quality = object_slot_stats.get(
                    'object_slot_quality', seg_feats.new_zeros((n_obj,))).to(
                        device=seg_feats.device, dtype=seg_feats.dtype)
                fg_purity = object_slot_stats.get(
                    'object_slot_fg_purity', seg_feats.new_zeros((n_obj,))).to(
                        device=seg_feats.device, dtype=seg_feats.dtype)
                bd_reliability = object_slot_stats.get(
                    'object_slot_bd_reliability', seg_feats.new_zeros((n_obj,))).to(
                        device=seg_feats.device, dtype=seg_feats.dtype)
                fg_bg = object_slot_stats.get(
                    'object_slot_fg_bg_contrast_vec', seg_feats.new_zeros((n_obj,))).to(
                        device=seg_feats.device, dtype=seg_feats.dtype)
                bd_bg = object_slot_stats.get(
                    'object_slot_bd_bg_contrast_vec', seg_feats.new_zeros((n_obj,))).to(
                        device=seg_feats.device, dtype=seg_feats.dtype)
                contrast_norm = boundary_contrast_delta.detach().norm(dim=-1).mean(dim=-1)
                slot_stats = torch.stack([
                    object_quality, fg_purity, bd_reliability,
                    torch.tanh(fg_bg / math.sqrt(float(self.embed_dims))),
                    torch.tanh(bd_bg / math.sqrt(float(self.embed_dims))),
                ], dim=-1)
                gate_in = torch.cat([
                    hidden[:, self.error_token_index], layout_stats, slot_stats
                ], dim=-1)
                reliability_gate_raw = torch.sigmoid(
                    self.reliability_gate_head(gate_in).squeeze(-1))
                gate_min = min(max(self.reliability_gate_min, 0.0), 1.0)
                gate_max = min(max(self.reliability_gate_max, gate_min), 1.0)
                reliability_gate = gate_min + (gate_max - gate_min) * reliability_gate_raw
            seg_feats = seg_feats + (
                self.boundary_contrast_scale * reliability_gate[:, None, None] *
                boundary_contrast_delta)
        token_router_weights = None
        segment_assignment_gate = seg_feats.new_ones((n_obj, self.num_segments))
        token_assignment_gate = role_slot_stats.get('region_slot_token_assignment_gate', None)
        if (token_assignment_gate is not None and token_assignment_gate.numel() > 0 and
                token_assignment_gate.dim() == 2 and
                token_assignment_gate.size(1) >= grid_start + self.num_grid_tokens):
            grid_assignment = token_assignment_gate[:, grid_start:grid_start + self.num_grid_tokens]
            segment_assignment_gate = grid_assignment.view(n_obj, self.num_segments, self.num_minor_samples).mean(dim=-1)
        if self.use_token_router:
            layout_stats = torch.stack([
                active_segments.float() / max(float(self.num_segments), 1.0),
                wh.max(dim=-1).values / wh.min(dim=-1).values.clamp(min=1.0),
                wh.max(dim=-1).values / 1024.0,
                wh.min(dim=-1).values / 1024.0,
            ], dim=-1).to(device=seg_feats.device, dtype=seg_feats.dtype)
            router_in = torch.cat([seg_feats.mean(dim=1), layout_stats], dim=-1)
            token_router_weights = F.softmax(self.token_router(router_in), dim=-1)
            router_delta = (
                token_router_weights[:, 0:1, None] * seg_feats +
                token_router_weights[:, 1:2, None] * boundary_contrast_delta +
                token_router_weights[:, 2:3, None] * hidden[:, self.error_token_index].unsqueeze(1))
            seg_feats = seg_feats + self.token_router_scale * router_delta

        delta = torch.tanh(self.vote_head(seg_feats).squeeze(-1)) * self.max_angle_residual
        segment_votes = wrap_pi_half(sampling_angles[:, None] + delta)
        raw_weights = self.weight_head(seg_feats).squeeze(-1)
        assignment_logit_bias = raw_weights.new_zeros(raw_weights.shape)
        if self.region_slot_assignment_logit_scale > 0:
            assignment_logit_bias = segment_assignment_gate.to(raw_weights.dtype).clamp(
                min=1e-4).log()
            assignment_logit_bias = assignment_logit_bias - assignment_logit_bias.mean(
                dim=1, keepdim=True)
            if self.region_slot_assignment_logit_clip > 0:
                assignment_logit_bias = assignment_logit_bias.clamp(
                    min=-self.region_slot_assignment_logit_clip,
                    max=self.region_slot_assignment_logit_clip)
            raw_weights = raw_weights + self.region_slot_assignment_logit_scale * assignment_logit_bias
        if active_segments is None:
            active_segments = centers.new_full((n_obj,), self.num_segments)
        active_segments = active_segments.to(device=device).long().clamp(
            min=1, max=self.num_segments)
        seg_ids = torch.arange(self.num_segments, device=device)
        center = (self.num_segments - 1) / 2
        dist = (seg_ids.float() - center).abs().unsqueeze(0)
        active_radius = ((active_segments.float() - 1) / 2).unsqueeze(1)
        active_mask = dist <= (active_radius + 1e-6)
        if self.training and self.segment_dropout > 0:
            if segment_dropout_weight is None:
                drop_prob = raw_weights.new_full((n_obj, 1), self.segment_dropout)
            else:
                drop_prob = (self.segment_dropout * segment_dropout_weight.to(
                    device=device, dtype=raw_weights.dtype).view(-1, 1).clamp(0, 1))
            keep = torch.rand_like(raw_weights) > drop_prob
            center_id = self.num_segments // 2
            keep[:, center_id] = True
            active_mask = active_mask & keep
        if self.use_segment_gate:
            gate_logits = self.gate_head(seg_feats).squeeze(-1)
            gate_temp = max(self.segment_gate_temperature, 1e-6)
            segment_gates = self.segment_gate_floor + (1.0 - self.segment_gate_floor) * torch.sigmoid(
                gate_logits / gate_temp)
        else:
            segment_gates = raw_weights.new_ones(raw_weights.shape)
        segment_weights = ((F.softplus(raw_weights) + 1e-4) *
                           active_mask.to(raw_weights.dtype) * segment_gates *
                           segment_assignment_gate.to(raw_weights.dtype))
        norm_w = segment_weights / segment_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        sin_sum = (norm_w * torch.sin(2 * segment_votes)).sum(dim=1)
        cos_sum = (norm_w * torch.cos(2 * segment_votes)).sum(dim=1)
        axis_angle = 0.5 * torch.atan2(sin_sum, cos_sum)
        axis_angle = wrap_pi_half(axis_angle)

        d_vote = wrap_pi_half(segment_votes - axis_angle[:, None])
        vote_std = torch.sqrt((norm_w * d_vote.square()).sum(dim=1).clamp(min=0)).mean()
        effective_votes = (1.0 / norm_w.square().sum(dim=1).clamp(min=1e-6)).mean()
        weight_entropy = (-(norm_w * norm_w.clamp(min=1e-6).log()).sum(dim=1)).mean()
        axis_quality = torch.sigmoid(self.quality_head(hidden[:, self.error_token_index]).squeeze(-1))
        refine_delta = torch.tanh(self.refine_head(hidden[:, self.error_token_index]))
        center_delta = refine_delta[:, :2] * self.max_center_delta
        log_wh_delta = refine_delta[:, 2:4] * self.max_log_wh_delta
        if self.use_boundary_refine:
            segment_boundary_delta = torch.tanh(self.boundary_head(seg_feats)) * self.max_boundary_delta
            segment_boundary_delta = segment_boundary_delta * active_mask.to(segment_boundary_delta.dtype).unsqueeze(-1)
            boundary_delta = (norm_w.unsqueeze(-1) * segment_boundary_delta).sum(dim=1)
            boundary_center_delta = 0.5 * (boundary_delta[:, 0] + boundary_delta[:, 1])
            boundary_scale = (1.0 + boundary_delta[:, 1] - boundary_delta[:, 0]).clamp(min=0.2, max=5.0)
            boundary_log_minor_delta = boundary_scale.log()
        else:
            segment_boundary_delta = centers.new_zeros((n_obj, self.num_segments, 2))
            boundary_delta = centers.new_zeros((n_obj, 2))
            boundary_center_delta = centers.new_zeros((n_obj,))
            boundary_log_minor_delta = centers.new_zeros((n_obj,))
        zero = centers.sum() * 0
        return dict(
            axis_angle=axis_angle,
            segment_votes=segment_votes,
            segment_weights=norm_w,
            axis_quality=axis_quality,
            segment_gates=segment_gates,
            center_delta=center_delta,
            log_wh_delta=log_wh_delta,
            segment_boundary_delta=segment_boundary_delta,
            boundary_delta=boundary_delta,
            boundary_center_delta=boundary_center_delta,
            boundary_log_minor_delta=boundary_log_minor_delta,
            vote_std=vote_std,
            effective_votes=effective_votes,
            token_oob_ratio=oob,
            weight_entropy=weight_entropy,
            active_segments_mean=active_segments.float().mean(),
            segment_active_mask=active_mask.to(segment_votes.dtype),
            token_router_axis=(token_router_weights[:, 0].mean().detach()
                               if token_router_weights is not None else zero),
            token_router_boundary=(token_router_weights[:, 1].mean().detach()
                                   if token_router_weights is not None else zero),
            token_router_context=(token_router_weights[:, 2].mean().detach()
                                  if token_router_weights is not None else zero),
            boundary_contrast_delta=boundary_contrast_delta.detach().norm(dim=-1).mean(),
            reliability_gate_mean=reliability_gate.detach().mean(),
            reliability_gate_min=reliability_gate.detach().min() if reliability_gate.numel() > 0 else zero,
            reliability_gate_max=reliability_gate.detach().max() if reliability_gate.numel() > 0 else zero,
            reliability_gate_entropy=(-(
                reliability_gate.detach().clamp(min=1e-6, max=1 - 1e-6) *
                reliability_gate.detach().clamp(min=1e-6, max=1 - 1e-6).log() +
                (1 - reliability_gate.detach()).clamp(min=1e-6, max=1 - 1e-6) *
                (1 - reliability_gate.detach()).clamp(min=1e-6, max=1 - 1e-6).log())).mean(),
            reliability_gate_raw=reliability_gate_raw.detach().mean(),
            region_slot_segment_assignment=segment_assignment_gate.detach(),
            region_slot_segment_assignment_mean=segment_assignment_gate.detach().mean(),
            region_slot_segment_assignment_min=segment_assignment_gate.detach().min(),
            region_slot_segment_assignment_max=segment_assignment_gate.detach().max(),
            region_slot_assignment_logit_bias_abs=assignment_logit_bias.detach().abs().mean(),
            **role_slot_stats)
