# Copyright (c) OpenMMLab. All rights reserved.
import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import box_iou_rotated
from mmdet.models.utils import filter_scores_and_topk, multi_apply
from mmdet.structures.bbox import cat_boxes, get_box_tensor
from mmdet.utils import (ConfigType, InstanceList, OptConfigType,
                         OptInstanceList, reduce_mean)
from mmengine import ConfigDict
from mmengine.logging import MessageHub
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.dense_heads.rotated_fcos_head import RotatedFCOSHead
from fasa.models.utils.segmented_axis_token_transformer import (
    SegmentedAxisTokenTransformer, wrap_pi_half)
from mmrotate.registry import MODELS
from mmrotate.structures import RotatedBoxes

INF = 1e8


class PlainRegAdapter(nn.Module):
    """Zero-initialized residual 1x1 MLP adapter for bbox/angle regression."""

    def __init__(self,
                 channels: int,
                 hidden_channels: int = 1280,
                 layer_scale_init: float = 1e-3,
                 num_blocks: int = 1):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            block = nn.Sequential(
                nn.Conv2d(channels, hidden_channels, 1),
                nn.GELU(),
                nn.Conv2d(hidden_channels, channels, 1))
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
            self.blocks.append(block)
        self.layer_scale = nn.Parameter(
            torch.full((num_blocks,), float(layer_scale_init)))

    def forward(self, x: Tensor) -> Tensor:
        out = x
        for idx, block in enumerate(self.blocks):
            out = out + self.layer_scale[idx] * block(out)
        return out


class PureSlotRegAdapter(nn.Module):
    """Foreground/boundary/background SLOT adapter for stage2 reg features."""

    def __init__(self,
                 channels: int,
                 hidden_channels: int = 512,
                 kernel_size: int = 5,
                 residual_scale: float = 0.08,
                 gate_min: float = 0.50,
                 aspect_gate: bool = True,
                 aspect_thr: float = 2.0,
                 aspect_slope: float = 1.5,
                 aspect_min: float = 0.35,
                 affect_centerness: bool = True,
                 use_geometry_prior: bool = False,
                 geometry_prior_strength: float = 0.65,
                 role_aware_head: bool = False,
                 cls_residual_scale: float = 0.04,
                 ctr_residual_scale: float = 0.04,
                 cls_logit_scale: float = 0.0,
                 cls_logit_channels: int = 1,
                 ctr_logit_scale: float = 0.0,
                 role_aux_loss_weight: float = 0.0,
                 role_entropy_weight: float = 0.0,
                 role_balance_weight: float = 0.0,
                 role_balance_target: Tuple[float, float, float] = (0.30, 0.45, 0.25)):
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.residual_scale = float(residual_scale)
        self.gate_min = float(gate_min)
        self.aspect_gate = bool(aspect_gate)
        self.aspect_thr = float(aspect_thr)
        self.aspect_slope = float(aspect_slope)
        self.aspect_min = float(aspect_min)
        self.affect_centerness = bool(affect_centerness)
        self.use_geometry_prior = bool(use_geometry_prior)
        self.geometry_prior_strength = float(geometry_prior_strength)
        self.role_aware_head = bool(role_aware_head)
        self.cls_residual_scale = float(cls_residual_scale)
        self.ctr_residual_scale = float(ctr_residual_scale)
        self.cls_logit_scale = float(cls_logit_scale)
        self.cls_logit_channels = int(cls_logit_channels)
        self.ctr_logit_scale = float(ctr_logit_scale)
        self.role_aux_loss_weight = float(role_aux_loss_weight)
        self.role_entropy_weight = float(role_entropy_weight)
        self.role_balance_weight = float(role_balance_weight)

        padding = self.kernel_size // 2
        self.role_head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(32, channels),
            nn.GELU(),
            nn.Conv2d(channels, 3, 1))
        self.local_pool = nn.AvgPool2d(
            kernel_size=self.kernel_size, stride=1, padding=padding)
        fg_kernel, bd_kernel, bg_kernel = self._build_geometry_kernels(
            self.kernel_size)
        self.register_buffer('pure_slot_fg_kernel', fg_kernel, persistent=False)
        self.register_buffer('pure_slot_bd_kernel', bd_kernel, persistent=False)
        self.register_buffer('pure_slot_bg_kernel', bg_kernel, persistent=False)
        self.register_buffer(
            'pure_slot_role_balance_target',
            torch.tensor(role_balance_target, dtype=torch.float32),
            persistent=False)
        self.delta_proj = nn.Sequential(
            nn.Conv2d(channels * 6 + 3, hidden_channels, 1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, 1))
        self.gate_head = nn.Sequential(
            nn.Conv2d(channels * 3 + 3, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, 1, 1))
        if self.role_aware_head:
            self.cls_proj = nn.Sequential(
                nn.Conv2d(channels * 3 + 3, hidden_channels, 1),
                nn.GELU(),
                nn.Conv2d(hidden_channels, channels, 1))
            self.ctr_proj = nn.Sequential(
                nn.Conv2d(channels * 4 + 3, hidden_channels, 1),
                nn.GELU(),
                nn.Conv2d(hidden_channels, channels, 1))
            self.cls_logit_proj = nn.Sequential(
                nn.Conv2d(channels * 3 + 3, hidden_channels, 1),
                nn.GELU(),
                nn.Conv2d(hidden_channels, self.cls_logit_channels, 1))
            self.ctr_logit_proj = nn.Sequential(
                nn.Conv2d(channels * 4 + 3, hidden_channels, 1),
                nn.GELU(),
                nn.Conv2d(hidden_channels, 1, 1))
        else:
            self.cls_proj = None
            self.ctr_proj = None
            self.cls_logit_proj = None
            self.ctr_logit_proj = None

        nn.init.zeros_(self.role_head[-1].weight)
        nn.init.zeros_(self.role_head[-1].bias)
        nn.init.zeros_(self.delta_proj[-1].weight)
        nn.init.zeros_(self.delta_proj[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)
        if self.cls_proj is not None:
            nn.init.zeros_(self.cls_proj[-1].weight)
            nn.init.zeros_(self.cls_proj[-1].bias)
        if self.ctr_proj is not None:
            nn.init.zeros_(self.ctr_proj[-1].weight)
            nn.init.zeros_(self.ctr_proj[-1].bias)
        if self.cls_logit_proj is not None:
            nn.init.zeros_(self.cls_logit_proj[-1].weight)
            nn.init.zeros_(self.cls_logit_proj[-1].bias)
        if self.ctr_logit_proj is not None:
            nn.init.zeros_(self.ctr_logit_proj[-1].weight)
            nn.init.zeros_(self.ctr_logit_proj[-1].bias)

    @staticmethod
    def _normalize_kernel(kernel: Tensor) -> Tensor:
        return kernel / kernel.sum().clamp(min=1e-6)

    def _build_geometry_kernels(self, kernel_size: int) -> Tuple[Tensor, Tensor, Tensor]:
        coords = torch.linspace(-1.0, 1.0, steps=kernel_size)
        yy, xx = torch.meshgrid(coords, coords, indexing='ij')
        radius = torch.sqrt(xx.square() + yy.square()).clamp(max=1.5)
        fg = torch.exp(-0.5 * (radius / 0.38).square())
        bd = torch.exp(-0.5 * ((radius - 0.62) / 0.20).square())
        bg = torch.sigmoid((radius - 0.72) * 8.0)
        uniform = torch.ones_like(fg) / float(kernel_size * kernel_size)
        strength = min(max(self.geometry_prior_strength, 0.0), 1.0)
        fg = (1.0 - strength) * uniform + strength * self._normalize_kernel(fg)
        bd = (1.0 - strength) * uniform + strength * self._normalize_kernel(bd)
        bg = (1.0 - strength) * uniform + strength * self._normalize_kernel(bg)
        return (self._normalize_kernel(fg).view(1, 1, kernel_size, kernel_size),
                self._normalize_kernel(bd).view(1, 1, kernel_size, kernel_size),
                self._normalize_kernel(bg).view(1, 1, kernel_size, kernel_size))

    def _weighted_pool(self, x: Tensor, kernel: Tensor) -> Tensor:
        pad = self.kernel_size // 2
        if x.size(1) == 1:
            return F.conv2d(x, kernel.to(dtype=x.dtype), padding=pad)
        weight = kernel.to(dtype=x.dtype).expand(x.size(1), 1, self.kernel_size, self.kernel_size)
        return F.conv2d(x, weight, padding=pad, groups=x.size(1))

    def _role_context(self, x: Tensor, prob: Tensor, kernel: Tensor = None) -> Tensor:
        if self.use_geometry_prior and kernel is not None:
            num = self._weighted_pool(x * prob, kernel)
            den = self._weighted_pool(prob, kernel).clamp(min=1e-4)
            return num / den
        num = self.local_pool(x * prob)
        den = self.local_pool(prob).clamp(min=1e-4)
        return num / den

    def forward(self, x: Tensor, aspect: Tensor = None) -> Tuple[Tensor, Dict[str, Tensor]]:
        role_prob = torch.softmax(self.role_head(x), dim=1)
        fg_prob = role_prob[:, 0:1]
        bd_prob = role_prob[:, 1:2]
        bg_prob = role_prob[:, 2:3]

        fg_ctx = self._role_context(x, fg_prob, self.pure_slot_fg_kernel)
        bd_ctx = self._role_context(x, bd_prob, self.pure_slot_bd_kernel)
        bg_ctx = self._role_context(x, bg_prob, self.pure_slot_bg_kernel)
        fg_bg = fg_ctx - bg_ctx
        bd_bg = bd_ctx - bg_ctx

        delta_in = torch.cat(
            [x, fg_ctx, bd_ctx, bg_ctx, fg_bg, bd_bg, role_prob], dim=1)
        delta = self.delta_proj(delta_in)
        gate_in = torch.cat([x, fg_bg, bd_bg, role_prob], dim=1)
        gate = torch.sigmoid(self.gate_head(gate_in))
        gate = self.gate_min + (1.0 - self.gate_min) * gate

        if self.aspect_gate and aspect is not None:
            aspect_factor = torch.sigmoid(
                self.aspect_slope * (aspect - self.aspect_thr))
            aspect_factor = self.aspect_min + (1.0 - self.aspect_min) * aspect_factor
        else:
            aspect_factor = torch.ones_like(gate)

        delta = self.residual_scale * gate * aspect_factor * delta
        out = x + delta
        cls_delta = None
        ctr_delta = None
        cls_logit_delta = None
        ctr_logit_delta = None
        if self.role_aware_head:
            cls_in = torch.cat([x, fg_bg, bg_ctx, role_prob], dim=1)
            ctr_in = torch.cat([x, fg_ctx, bd_ctx, bg_ctx, role_prob], dim=1)
            cls_delta = self.cls_residual_scale * gate * aspect_factor * self.cls_proj(cls_in)
            ctr_delta = self.ctr_residual_scale * gate * aspect_factor * self.ctr_proj(ctr_in)
            cls_logit_delta = self.cls_logit_scale * gate * aspect_factor * self.cls_logit_proj(cls_in)
            ctr_logit_delta = self.ctr_logit_scale * gate * aspect_factor * self.ctr_logit_proj(ctr_in)

        entropy = -(role_prob * role_prob.clamp(min=1e-6).log()).sum(dim=1).mean()
        role_mean = role_prob.mean(dim=(0, 2, 3))
        target = self.pure_slot_role_balance_target.to(
            device=role_mean.device, dtype=role_mean.dtype)
        target = target / target.sum().clamp(min=1e-6)
        balance_loss = F.mse_loss(role_mean, target)
        aux_loss = self.role_aux_loss_weight * (
            self.role_entropy_weight * entropy +
            self.role_balance_weight * balance_loss)
        stats = dict(
            fg=fg_prob.detach().mean(),
            bd=bd_prob.detach().mean(),
            bg=bg_prob.detach().mean(),
            entropy=entropy.detach(),
            gate=gate.detach().mean(),
            aspect_gate=aspect_factor.detach().mean(),
            delta=delta.detach().abs().mean(),
            role_cls_delta=x.new_tensor(0.0) if cls_delta is None else cls_delta.detach().abs().mean(),
            role_ctr_delta=x.new_tensor(0.0) if ctr_delta is None else ctr_delta.detach().abs().mean(),
            role_cls_logit_delta=x.new_tensor(0.0) if cls_logit_delta is None else cls_logit_delta.detach().abs().mean(),
            role_ctr_logit_delta=x.new_tensor(0.0) if ctr_logit_delta is None else ctr_logit_delta.detach().abs().mean(),
            prior=x.new_tensor(1.0 if self.use_geometry_prior else 0.0).detach(),
            fg_bg_contrast=fg_bg.detach().abs().mean(),
            bd_bg_contrast=bd_bg.detach().abs().mean(),
            aux_loss=aux_loss,
            role_balance_loss=balance_loss.detach())
        if cls_delta is not None:
            stats['_cls_delta'] = cls_delta
        if ctr_delta is not None:
            stats['_ctr_delta'] = ctr_delta
        if cls_logit_delta is not None:
            stats['_cls_logit_delta'] = cls_logit_delta
        if ctr_logit_delta is not None:
            stats['_ctr_logit_delta'] = ctr_logit_delta
        return out, stats


class HorizontalGridTokenAdapter(nn.Module):
    """Grid/axis structural token Transformer with zero-init reg adapter."""

    def __init__(self,
                 channels: int,
                 embed_dims: int = 64,
                 num_heads: int = 4,
                 num_layers: int = 1,
                 ffn_dims: int = 128,
                 adapter_hidden_channels: int = 768,
                 num_levels: int = 5,
                 layer_scale_init: float = 1e-3,
                 dropout: float = 0.0,
                 max_sequences_per_chunk: int = 4096,
                 token_mode: str = 'horizontal_grid',
                 axis_source: str = 'ar',
                 boundary_num_candidates: int = 9,
                 boundary_rho: float = 0.75,
                 weak_boundary_loss_weight: float = 0.0,
                 weak_boundary_tau: float = 0.2):
        super().__init__()
        self.channels = int(channels)
        self.embed_dims = int(embed_dims)
        self.num_levels = int(num_levels)
        self.max_sequences_per_chunk = int(max_sequences_per_chunk)
        self.token_mode = str(token_mode)
        self.axis_source = str(axis_source)
        self.boundary_num_candidates = int(boundary_num_candidates)
        self.boundary_rho = float(boundary_rho)
        self.weak_boundary_loss_weight = float(weak_boundary_loss_weight)
        self.weak_boundary_tau = float(weak_boundary_tau)

        alphas = torch.tensor([-5 / 12, -3 / 12, -1 / 12, 1 / 12, 3 / 12, 5 / 12], dtype=torch.float32)
        betas = torch.tensor([-1 / 3, 0.0, 1 / 3], dtype=torch.float32)
        yy, xx = torch.meshgrid(betas, alphas, indexing='ij')
        offsets = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        self.register_buffer('grid_offsets', offsets, persistent=False)
        self.register_buffer('segment_alphas', alphas, persistent=False)
        self.register_buffer('side_betas', betas, persistent=False)
        cand = torch.linspace(-self.boundary_rho, self.boundary_rho, max(self.boundary_num_candidates, 3))
        self.register_buffer('boundary_candidates', cand, persistent=False)

        self.token_proj = nn.Linear(channels, embed_dims)
        pos_dim = 2 if self.token_mode == 'horizontal_grid' else 5
        self.pos_mlp = nn.Sequential(
            nn.Linear(pos_dim, embed_dims), nn.GELU(), nn.Linear(embed_dims, embed_dims))
        self.level_embed = nn.Embedding(num_levels, embed_dims)
        self.geo_token = nn.Parameter(torch.zeros(1, 1, embed_dims))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dims,
            nhead=num_heads,
            dim_feedforward=ffn_dims,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.z_to_reg = nn.Linear(embed_dims, channels)
        self.adapter = nn.Sequential(
            nn.Conv2d(channels * 2, adapter_hidden_channels, 1),
            nn.GELU(),
            nn.Conv2d(adapter_hidden_channels, channels, 1))
        self.layer_scale = nn.Parameter(torch.tensor(float(layer_scale_init)))
        if self.token_mode in ('boundary_distribution', 'weak_boundary'):
            self.boundary_score = nn.Sequential(
                nn.Linear(channels, embed_dims),
                nn.GELU(),
                nn.Linear(embed_dims, 2))
        else:
            self.boundary_score = None
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def _mesh_centers(self, bbox_dist_img: Tensor, stride: int):
        b, _, h, w = bbox_dist_img.shape
        dtype = bbox_dist_img.dtype
        device = bbox_dist_img.device
        xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * float(stride)
        ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * float(stride)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        return xx.view(1, h, w).expand(b, h, w), yy.view(1, h, w).expand(b, h, w)

    def _bbox_geometry(self, bbox_dist_img: Tensor, stride: int):
        xx, yy = self._mesh_centers(bbox_dist_img, stride)
        l = bbox_dist_img[:, 0]
        t = bbox_dist_img[:, 1]
        r = bbox_dist_img[:, 2]
        bb = bbox_dist_img[:, 3]
        cx = xx + (r - l) * 0.5
        cy = yy + (bb - t) * 0.5
        ww = (l + r).clamp(min=1e-4)
        hh = (t + bb).clamp(min=1e-4)
        return cx, cy, ww, hh

    def build_grid_coordinates(self, bbox_dist_img: Tensor, stride: int) -> Tensor:
        cx, cy, ww, hh = self._bbox_geometry(bbox_dist_img, stride)
        offsets = self.grid_offsets.to(device=bbox_dist_img.device, dtype=bbox_dist_img.dtype)
        gx = cx.unsqueeze(-1) + offsets[:, 0].view(1, 1, 1, -1) * ww.unsqueeze(-1)
        gy = cy.unsqueeze(-1) + offsets[:, 1].view(1, 1, 1, -1) * hh.unsqueeze(-1)
        return torch.stack([gx, gy], dim=-1)

    def _axis_angle(self, angle_img: Tensor, ww: Tensor, hh: Tensor) -> Tensor:
        if self.axis_source == 'horizontal' or angle_img is None:
            return ww.new_zeros(ww.shape)
        if self.axis_source == 'random':
            return torch.rand_like(ww) * math.pi - math.pi / 2
        angle = angle_img[:, 0] if angle_img.dim() == 4 else angle_img
        return torch.where(ww >= hh, angle, angle + math.pi / 2)

    def build_axis_grid_coordinates(self, bbox_dist_img: Tensor, stride: int,
                                    angle_img: Tensor = None) -> Tuple[Tensor, Tensor]:
        cx, cy, ww, hh = self._bbox_geometry(bbox_dist_img, stride)
        theta = self._axis_angle(angle_img, ww, hh)
        major = torch.maximum(ww, hh)
        minor = torch.minimum(ww, hh)
        ux = torch.cos(theta)
        uy = torch.sin(theta)
        vx = -uy
        vy = ux
        offsets = self.grid_offsets.to(device=bbox_dist_img.device, dtype=bbox_dist_img.dtype)
        gx = (cx.unsqueeze(-1) +
              offsets[:, 0].view(1, 1, 1, -1) * major.unsqueeze(-1) * ux.unsqueeze(-1) +
              offsets[:, 1].view(1, 1, 1, -1) * minor.unsqueeze(-1) * vx.unsqueeze(-1))
        gy = (cy.unsqueeze(-1) +
              offsets[:, 0].view(1, 1, 1, -1) * major.unsqueeze(-1) * uy.unsqueeze(-1) +
              offsets[:, 1].view(1, 1, 1, -1) * minor.unsqueeze(-1) * vy.unsqueeze(-1))
        return torch.stack([gx, gy], dim=-1), theta

    def sample_tokens(self, feat: Tensor, coords_img: Tensor, stride: int) -> Tuple[Tensor, Tensor]:
        b, c, h, w = feat.shape
        coords = coords_img.to(dtype=feat.dtype)
        grid_x = (coords[..., 0] / float(stride)) * (2.0 / max(w, 1)) - 1.0
        grid_y = (coords[..., 1] / float(stride)) * (2.0 / max(h, 1)) - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1)
        oob = ((grid_x < -1.0) | (grid_x > 1.0) | (grid_y < -1.0) | (grid_y > 1.0)).to(feat.dtype).mean()
        n = coords.size(-2)
        grid = grid.reshape(b, h * w * n, 1, 2).clamp(min=-2.0, max=2.0)
        sampled = F.grid_sample(
            feat.float(), grid.float(), mode='bilinear', padding_mode='zeros',
            align_corners=False).to(feat.dtype)
        sampled = sampled.squeeze(-1).transpose(1, 2).reshape(b * h * w, n, c)
        return sampled, oob

    def sample_flat_tokens(self, feat: Tensor, coords_flat: Tensor, stride: int) -> Tuple[Tensor, Tensor]:
        b, c, h, w = feat.shape
        coords = coords_flat.to(dtype=feat.dtype)
        grid_x = (coords[..., 0] / float(stride)) * (2.0 / max(w, 1)) - 1.0
        grid_y = (coords[..., 1] / float(stride)) * (2.0 / max(h, 1)) - 1.0
        oob = ((grid_x < -1.0) | (grid_x > 1.0) | (grid_y < -1.0) | (grid_y > 1.0)).to(feat.dtype).mean()
        m, n = coords.size(1), coords.size(2)
        grid = torch.stack([grid_x, grid_y], dim=-1).reshape(b, m * n, 1, 2).clamp(min=-2.0, max=2.0)
        sampled = F.grid_sample(
            feat.float(), grid.float(), mode='bilinear', padding_mode='zeros',
            align_corners=False).to(feat.dtype)
        sampled = sampled.squeeze(-1).transpose(1, 2).reshape(b * m, n, c)
        return sampled, oob

    def build_boundary_coordinates(self, feat: Tensor, bbox_dist_img: Tensor,
                                   stride: int, angle_img: Tensor = None):
        cx, cy, ww, hh = self._bbox_geometry(bbox_dist_img, stride)
        theta = self._axis_angle(angle_img, ww, hh)
        major = torch.maximum(ww, hh)
        minor = torch.minimum(ww, hh)
        ux = torch.cos(theta)
        uy = torch.sin(theta)
        vx = -uy
        vy = ux
        device = bbox_dist_img.device
        dtype = bbox_dist_img.dtype
        alphas = self.segment_alphas.to(device=device, dtype=dtype)
        cand = self.boundary_candidates.to(device=device, dtype=dtype)
        b, _, h, w = bbox_dist_img.shape
        seg_x = cx.unsqueeze(-1) + alphas.view(1, 1, 1, 6) * major.unsqueeze(-1) * ux.unsqueeze(-1)
        seg_y = cy.unsqueeze(-1) + alphas.view(1, 1, 1, 6) * major.unsqueeze(-1) * uy.unsqueeze(-1)
        cand_x = seg_x.unsqueeze(-1) + cand.view(1, 1, 1, 1, -1) * minor.unsqueeze(-1).unsqueeze(-1) * vx.unsqueeze(-1).unsqueeze(-1)
        cand_y = seg_y.unsqueeze(-1) + cand.view(1, 1, 1, 1, -1) * minor.unsqueeze(-1).unsqueeze(-1) * vy.unsqueeze(-1).unsqueeze(-1)
        cand_coords = torch.stack([cand_x, cand_y], dim=-1).reshape(b, h * w, 6 * cand.numel(), 2)
        flat_total = b * h * w
        chunk = max(min(self.max_sequences_per_chunk, h * w), 1)
        t_left_chunks = []
        t_right_chunks = []
        entropy_sum = feat.new_zeros(())
        oob_sum = feat.new_zeros(())
        weak_loss_sum = feat.new_zeros(())
        weak_peak_sum = feat.new_zeros(())
        weak_count = 0
        for bi in range(b):
            feat_one = feat[bi:bi + 1]
            for start in range(0, h * w, chunk):
                end = min(start + chunk, h * w)
                coords_part = cand_coords[bi:bi + 1, start:end].detach()
                cand_tokens, cand_oob_part = self.sample_flat_tokens(feat_one, coords_part, stride)
                cand_tokens = cand_tokens.reshape(-1, 6, cand.numel(), self.channels)
                if self.boundary_score is not None:
                    logits = self.boundary_score(cand_tokens)
                else:
                    logits = cand_tokens.new_zeros(*cand_tokens.shape[:3], 2)
                left_probs = F.softmax(logits[..., 0], dim=-1)
                right_probs = F.softmax(logits[..., 1], dim=-1)
                t_left_part = (left_probs * cand.view(1, 1, -1)).sum(dim=-1).clamp(max=0.0)
                t_right_part = (right_probs * cand.view(1, 1, -1)).sum(dim=-1).clamp(min=0.0)
                t_left_chunks.append(t_left_part)
                t_right_chunks.append(t_right_part)
                entropy_part = -0.5 * (
                    (left_probs * left_probs.clamp(min=1e-6).log()).sum(dim=-1) +
                    (right_probs * right_probs.clamp(min=1e-6).log()).sum(dim=-1))
                entropy_sum = entropy_sum + entropy_part.float().mean() * float(end - start)
                oob_sum = oob_sum + cand_oob_part.float() * float(end - start)
                if self.training and self.weak_boundary_loss_weight > 0:
                    feat_f = cand_tokens.float()
                    edge = (feat_f[:, :, 1:] - feat_f[:, :, :-1]).abs().mean(dim=-1)
                    evidence = F.pad(edge, (1, 0))
                    q = F.softmax((evidence / max(self.weak_boundary_tau, 1e-6)).detach(), dim=-1)
                    kl_left = (q * (q.clamp(min=1e-6).log() - left_probs.float().clamp(min=1e-6).log())).sum(dim=-1)
                    kl_right = (q * (q.clamp(min=1e-6).log() - right_probs.float().clamp(min=1e-6).log())).sum(dim=-1)
                    weak_loss_part = 0.5 * (kl_left.mean() + kl_right.mean()) * self.weak_boundary_loss_weight
                    weak_loss_sum = weak_loss_sum + weak_loss_part * float(end - start)
                    weak_peak_sum = weak_peak_sum + q.max(dim=-1).values.detach().float().mean() * float(end - start)
                    weak_count += end - start
        t_left = torch.cat(t_left_chunks, dim=0)
        t_right = torch.cat(t_right_chunks, dim=0)
        t_left_img = t_left.reshape(b, h, w, 6)
        t_right_img = t_right.reshape(b, h, w, 6)
        center_t = torch.zeros_like(t_left_img)
        beta = torch.stack([t_left_img, center_t, t_right_img], dim=-2).reshape(b, h, w, 18)
        alpha = alphas.view(1, 1, 1, 6).expand(b, h, w, 6)
        alpha = torch.stack([alpha, alpha, alpha], dim=-2).reshape(b, h, w, 18)
        gx = (cx.unsqueeze(-1) + alpha * major.unsqueeze(-1) * ux.unsqueeze(-1) + beta * minor.unsqueeze(-1) * vx.unsqueeze(-1))
        gy = (cy.unsqueeze(-1) + alpha * major.unsqueeze(-1) * uy.unsqueeze(-1) + beta * minor.unsqueeze(-1) * vy.unsqueeze(-1))
        denom = float(max(flat_total, 1))
        stats = dict(
            boundary_entropy=(entropy_sum / denom).detach().float(),
            boundary_width=(t_right - t_left).detach().float().mean(),
            boundary_oob=(oob_sum / denom).detach().float())
        weak_loss = feat.sum() * 0
        if self.training and self.weak_boundary_loss_weight > 0:
            weak_loss = weak_loss_sum / float(max(weak_count, 1))
            stats['weak_boundary_kl'] = weak_loss.detach().float()
            stats['weak_boundary_peak'] = (weak_peak_sum / float(max(weak_count, 1))).detach().float()
        return torch.stack([gx, gy], dim=-1), theta, beta, stats, weak_loss

    def _pos_encoding(self, theta: Tensor, dynamic_offsets: Tensor, reg_feat: Tensor, level_idx: int) -> Tensor:
        if self.token_mode == 'horizontal_grid':
            return self.pos_mlp(self.grid_offsets.to(device=reg_feat.device, dtype=reg_feat.dtype)).view(1, 18, -1)
        base = self.grid_offsets.to(device=reg_feat.device, dtype=reg_feat.dtype)
        if dynamic_offsets is not None:
            alpha = self.segment_alphas.to(device=reg_feat.device, dtype=reg_feat.dtype).view(6, 1).expand(6, 3).reshape(-1)
            beta = dynamic_offsets.reshape(-1, 18).mean(dim=0)
            base = torch.stack([alpha, beta], dim=-1)
        cos2 = torch.cos(2 * theta.reshape(-1)).mean().to(dtype=reg_feat.dtype)
        sin2 = torch.sin(2 * theta.reshape(-1)).mean().to(dtype=reg_feat.dtype)
        level = reg_feat.new_full((18, 1), float(level_idx) / max(self.num_levels - 1, 1))
        pe_in = torch.cat([
            base,
            base.new_full((18, 1), cos2),
            base.new_full((18, 1), sin2),
            level
        ], dim=-1)
        return self.pos_mlp(pe_in).view(1, 18, -1)

    def forward(self, reg_feat: Tensor, bbox_dist_img: Tensor, stride: int,
                level_idx: int, angle_img: Tensor = None):
        b, c, h, w = reg_feat.shape
        weak_loss = reg_feat.sum() * 0
        extra_stats = {}
        dynamic_offsets = None
        if self.token_mode == 'horizontal_grid':
            coords_img = self.build_grid_coordinates(bbox_dist_img.detach(), stride)
            theta = reg_feat.new_zeros((b, h, w))
        elif self.token_mode == 'ar_axis':
            coords_img, theta = self.build_axis_grid_coordinates(
                bbox_dist_img.detach(), stride, None if angle_img is None else angle_img.detach())
        elif self.token_mode in ('boundary_distribution', 'weak_boundary'):
            coords_img, theta, dynamic_offsets, extra_stats, weak_loss = self.build_boundary_coordinates(
                reg_feat, bbox_dist_img.detach(), stride, None if angle_img is None else angle_img.detach())
            coords_img = coords_img.detach()
        else:
            raise ValueError(f'Unsupported token_mode: {self.token_mode}')
        sampled, oob = self.sample_tokens(reg_feat, coords_img, stride)
        pos = self._pos_encoding(theta, dynamic_offsets, reg_feat, level_idx)
        level = self.level_embed.weight[min(int(level_idx), self.num_levels - 1)].to(dtype=reg_feat.dtype)
        tokens = self.token_proj(sampled) + pos + level.view(1, 1, -1)
        geo = self.geo_token.to(dtype=reg_feat.dtype).expand(tokens.size(0), -1, -1)
        seq = torch.cat([geo, tokens], dim=1)
        outs = []
        chunk = max(self.max_sequences_per_chunk, 1)
        for start in range(0, seq.size(0), chunk):
            outs.append(self.transformer(seq[start:start + chunk])[:, 0])
        z_grid = torch.cat(outs, dim=0)
        z_reg = self.z_to_reg(z_grid).reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        delta = self.adapter(torch.cat([reg_feat, z_reg], dim=1))
        out = reg_feat + self.layer_scale.to(dtype=reg_feat.dtype) * delta
        ratio = (self.layer_scale.to(dtype=reg_feat.dtype) * delta).norm() / (reg_feat.norm() + 1e-6)
        stats = dict(
            z_mean=z_grid.detach().float().mean(),
            z_std=z_grid.detach().float().std(unbiased=False),
            delta_mean=delta.detach().float().mean(),
            delta_std=delta.detach().float().std(unbiased=False),
            delta_l2=delta.detach().float().norm(),
            gamma=self.layer_scale.detach().float(),
            ratio=ratio.detach().float(),
            oob=oob.detach().float())
        stats.update(extra_stats)
        zero = oob.detach().float() * 0
        stats.setdefault('boundary_entropy', zero)
        stats.setdefault('boundary_width', zero)
        stats.setdefault('boundary_oob', zero)
        stats.setdefault('weak_boundary_kl', zero)
        stats.setdefault('weak_boundary_peak', zero)
        stats['weak_loss'] = weak_loss
        return out, coords_img.detach(), stats


@MODELS.register_module(name='FASAHead')
class FASAHead(RotatedFCOSHead):
    """Anchor-free head used in `H2RBox-v2 <https://arxiv.org/abs/2304.04403`_.

    Args:
        num_classes (int): Number of categories excluding the background
            category.
        in_channels (int): Number of channels in the input feature map.
        angle_version (str): Angle representations. Defaults to 'le90'.
        use_hbbox_loss (bool): If true, use horizontal bbox loss and
            loss_angle should not be None. Defaults to False.
        scale_angle (bool): If true, add scale to angle pred branch.
            Defaults to True.
        angle_coder (:obj:`ConfigDict` or dict): Config of angle coder.
        h_bbox_coder (dict): Config of horzional bbox coder,
            only used when use_hbbox_loss is True.
        bbox_coder (:obj:`ConfigDict` or dict): Config of bbox coder. Defaults
            to 'DistanceAnglePointCoder'.
        loss_cls (:obj:`ConfigDict` or dict): Config of classification loss.
        loss_bbox (:obj:`ConfigDict` or dict): Config of localization loss.
        loss_centerness (:obj:`ConfigDict`, or dict): Config of centerness loss.
        loss_angle (:obj:`ConfigDict` or dict, Optional): Config of angle loss.
        loss_bbox_ss (:obj:`ConfigDict` or dict): Config of consistency loss.
        rotation_agnostic_classes (list): Ids of rotation agnostic category.
        weak_supervised (bool): If true, horizontal gtbox is input.
            Defaults to True.
        square_classes (list): Ids of the square category.
        crop_size (tuple[int]): Crop size from image center.
            Defaults to (768, 768).

    Example:
        >>> self = H2RBoxHead(11, 7)
        >>> feats = [torch.rand(1, 7, s, s) for s in [4, 8, 16, 32, 64]]
        >>> cls_score, bbox_pred, angle_pred, centerness = self.forward(feats)
        >>> assert len(cls_score) == len(self.scales)
    """  # noqa: E501

    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 angle_version: str = 'le90',
                 use_hbbox_loss: bool = False,
                 scale_angle: bool = False,
                 angle_coder: ConfigType = dict(type='PseudoAngleCoder'),
                 h_bbox_coder: ConfigType = dict(
                     type='mmdet.DistancePointBBoxCoder'),
                 bbox_coder: ConfigType = dict(type='DistanceAnglePointCoder'),
                 loss_cls: ConfigType = dict(
                     type='mmdet.FocalLoss',
                     use_sigmoid=True,
                     gamma=2.0,
                     alpha=0.25,
                     loss_weight=1.0),
                 loss_bbox: ConfigType = dict(
                     type='RotatedIoULoss', loss_weight=1.0),
                 loss_centerness: ConfigType = dict(
                     type='mmdet.CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 loss_angle: OptConfigType = None,
                 loss_symmetry_ss: ConfigType = dict(
                     type='H2RBoxV2ConsistencyLoss'),
                 rotation_agnostic_classes: list = None,
                 agnostic_resize_classes: list = None,
                 use_circumiou_loss=True,
                 use_standalone_angle=True,
                 use_reweighted_loss_bbox=False,
                 use_ar_ss: bool = False,
                 use_ar_residual_ws: bool = False,
                 use_ar_self_supervised: bool = False,
                 ar_keep_original_symmetry: bool = False,
                 ar_aux_loss_weight: float = 1.0,
                 ar_ws_start_epoch: int = 0,
                 ar_residual_weight_schedule: list = None,
                 ar_detach_angle_from_bbox: bool = False,
                 use_ar_quality_weight: bool = False,
                 ar_quality_weight_min: float = 0.1,
                 ar_quality_thr: float = 0.35,
                 use_ar_aux_loss: bool = False,
                 ar_aux_quality_weight_min: float = 0.0,
                 ar_aux_consistency_thr_deg: float = 25.0,
                 ar_aux_aspect_thr: float = 1.5,
                 loss_ar_ss: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=1.0, beta=0.1),
                 loss_ar_res_view: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.2, beta=0.1),
                 loss_ar_aux: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.05, beta=0.1),
                 use_axis_token_transformer: bool = False,
                 axis_token_cfg: ConfigType = dict(
                     embed_dims=128, num_heads=4, num_layers=2,
                     num_segments=5, num_minor_samples=3),
                 axis_start_epoch: int = 3,
                 axis_weight_schedule: list = None,
                 axis_use_adaptive_segments: bool = False,
                 axis_min_active_segments: int = 1,
                 axis_min_area_feat: float = 8.0,
                 axis_min_major_len_feat: float = 4.0,
                 axis_aspect_thr_1: float = 1.5,
                 axis_aspect_thr_3: float = 3.0,
                 axis_aspect_thr_5: float = 5.0,
                 axis_sampling_mode: str = 'teacher',
                 axis_pred_sampling_start_epoch: int = 4,
                 axis_pred_sampling_full_epoch: int = 9,
                 axis_mid_teacher_prob: float = 0.5,
                 axis_use_reliability_weight: bool = False,
                 axis_reliability_area_tau: float = 4.0,
                 axis_reliability_major_tau: float = 2.0,
                 axis_reliability_aspect_tau: float = 0.5,
                 axis_teacher_weight_min: float = 0.1,
                 axis_loss_weight_min: float = 0.0,
                 axis_vote_weight_min: float = 0.0,
                 axis_vote_reliability_power: float = 1.5,
                 axis_soft_active_segments: bool = False,
                 use_axis_refine_head: bool = False,
                 axis_refine_detach_geometry: bool = True,
                 axis_refine_align_centerness: bool = False,
                 use_geometry_quality_head: bool = False,
                 geometry_quality_score_gamma: float = 0.5,
                 geometry_quality_score_eps: float = 1e-4,
                 geometry_quality_score_mode: str = 'power',
                 geometry_quality_residual_alpha: float = 0.35,
                 geometry_quality_residual_beta: float = 0.25,
                 geometry_quality_residual_center: float = 0.5,
                 geometry_quality_calib_min: float = 0.0,
                 geometry_quality_calib_max: float = 1.0,
                 use_geometry_aware_cls_weight: bool = False,
                 geometry_cls_quality_lambda: float = 0.25,
                 geometry_cls_quality_min: float = 0.70,
                 geometry_cls_quality_power: float = 1.0,
                 geometry_cls_use_centerness: bool = True,
                 use_geometry_positive_reweight: bool = False,
                 geometry_pos_weight_min: float = 0.65,
                 geometry_pos_weight_power: float = 0.75,
                 geometry_pos_reweight_bbox: bool = False,
                 geometry_pos_reweight_ss: bool = True,
                 geometry_pos_reweight_axis: bool = True,
                 use_axis_boundary_refine: bool = False,
                 axis_boundary_target_weight: float = 1.0,
                 axis_use_uncertainty_gate: bool = False,
                 axis_gate_min: float = 0.15,
                 axis_gate_max: float = 0.50,
                 axis_gate_center: float = 0.45,
                 axis_gate_scale: float = 6.0,
                 axis_uncertainty_boundary_weight: float = 0.5,
                 axis_uncertainty_aspect_weight: float = 0.25,
                 axis_uncertainty_quality_weight: float = 0.25,
                 axis_use_refined_box_loss: bool = False,
                 axis_refined_box_loss_weight: float = 0.2,
                 axis_quality_target_mode: str = 'heuristic',
                 axis_use_quality_soft_fusion_loss: bool = False,
                 axis_quality_soft_fusion_loss_weight: float = 0.1,
                 axis_quality_fusion_min: float = 0.0,
                 axis_quality_fusion_max: float = 1.0,
                 axis_quality_delta_margin: float = 0.01,
                 axis_quality_delta_scale: float = 0.08,
                 axis_quality_iou_binary_thr: float = 0.35,
                 axis_quality_iou_binary_tau: float = 0.08,
                 axis_use_base_iou_protect: bool = False,
                 axis_base_iou_protect_thr: float = 0.60,
                 axis_base_iou_protect_tau: float = 0.08,
                 axis_base_iou_protect_min: float = 0.30,
                 axis_base_iou_protect_quality_min: float = 0.35,
                 axis_base_iou_identity_weight: float = 0.0,
                 axis_base_iou_identity_target_blend: float = 0.0,
                 axis_residual_lambda_max: float = 0.20,
                 axis_inference_refine: bool = False,
                 axis_inference_fusion_mode: str = 'none',
                 axis_inference_score_with_quality: bool = False,
                 axis_inference_quality_power: float = 1.0,
                 axis_inference_quality_min: float = 0.05,
                 axis_inference_quality_max: float = 1.0,
                 axis_inference_score_guard_low: float = 0.55,
                 axis_inference_score_guard_high: float = 0.85,
                 axis_inference_score_guard_min: float = 0.0,
                 axis_inference_score_guard_power: float = 1.0,
                 axis_inference_refine_topk: int = -1,
                 axis_inference_refine_score_low: float = 0.0,
                 axis_inference_refine_score_high: float = 1.0,
                 axis_inference_refine_min_aspect: float = 1.0,
                 axis_recall_preserve_score: bool = False,
                 axis_recall_score_floor: float = 0.052,
                 axis_recall_score_floor_max: float = 0.075,
                 axis_recall_quality_thr: float = 0.45,
                 axis_recall_quality_tau: float = 0.12,
                 axis_recall_aspect_thr: float = 1.4,
                 axis_recall_aspect_tau: float = 0.8,
                 axis_recall_min_gate: float = 0.35,
                 axis_recall_use_sat_quality: bool = False,
                 axis_recall_sat_quality_blend: float = 0.55,
                 axis_recall_slot_quality_blend: float = 0.30,
                 axis_recall_fg_purity_blend: float = 0.10,
                 axis_recall_bd_reliability_blend: float = 0.05,
                 axis_recall_slot_contrast_blend: float = 0.0,
                 axis_recall_slot_contrast_scale: float = 1.0,
                 axis_recall_quality_min_gate: float = 0.35,
                 use_axis_recall_objectness: bool = False,
                 axis_recall_objectness_loss_weight: float = 0.0,
                 axis_recall_objectness_focal_gamma: float = 2.0,
                 axis_recall_objectness_focal_alpha: float = 0.25,
                 axis_recall_objectness_use_centerness_target: bool = True,
                 axis_recall_objectness_score_gamma: float = 0.0,
                 axis_recall_objectness_gate_power: float = 1.0,
                 use_axis_slotsat_recall_scorer: bool = False,
                 axis_slotsat_recall_loss_weight: float = 0.0,
                 axis_slotsat_recall_score_blend: float = 0.0,
                 axis_slotsat_recall_detach_input: bool = True,
                 axis_joint_quality_score_fusion: bool = False,
                 axis_joint_quality_score_blend: float = 0.0,
                 axis_joint_quality_score_power: float = 1.0,
                 axis_joint_quality_score_min: float = 0.50,
                 use_axis_candidate_quality: bool = False,
                 axis_candidate_quality_loss_weight: float = 0.0,
                 axis_candidate_rank_loss_weight: float = 0.0,
                 axis_candidate_quality_score_gamma: float = 0.0,
                 axis_candidate_quality_direct_score: bool = False,
                 axis_candidate_quality_min_factor: float = 0.85,
                 axis_candidate_quality_max_factor: float = 1.15,
                 axis_candidate_quality_center: float = 0.50,
                 axis_candidate_quality_margin: float = 0.08,
                 axis_candidate_quality_target_blend: float = 0.35,
                 axis_uncertainty_weighted: bool = False,
                 axis_uncertainty_min_weight: float = 0.25,
                 axis_uncertainty_angle_scale: float = 4.0,
                 axis_quality_center_scale: float = 4.0,
                 axis_quality_wh_scale: float = 2.0,
                 axis_quality_angle_scale: float = 6.0,
                 axis_object_quality_target_blend: float = 0.0,
                 axis_object_quality_target_min: float = 0.20,
                 axis_object_quality_loss_weight: float = 0.0,
                 axis_decoupled_slot_quality: bool = False,
                 axis_fg_purity_loss_weight: float = 0.0,
                 axis_bd_reliability_loss_weight: float = 0.0,
                 axis_fg_purity_score_blend: float = 0.0,
                 axis_bd_reliability_quality_blend: float = 0.0,
                 axis_fg_purity_target_min: float = 0.20,
                 axis_bd_reliability_target_min: float = 0.20,
                 axis_region_slot_role_loss_weight: float = 0.0,
                 axis_region_slot_quality_loss_weight: float = 0.0,
                 axis_region_slot_quality_score_blend: float = 0.0,
                 axis_slot_reliability_blend: float = 0.0,
                 axis_slot_reliability_min: float = 0.05,
                 axis_slot_reliability_source: str = 'region',
                 use_r8_detached_objectness: bool = False,
                 r8_objectness_loss_weight: float = 0.0,
                 r8_objectness_focal_gamma: float = 2.0,
                 r8_objectness_focal_alpha: float = 0.25,
                 r8_objectness_use_centerness_target: bool = True,
                 r8_objectness_score_gamma: float = 0.0,
                 r8_objectness_score_min: float = 0.85,
                 r8_objectness_score_max: float = 1.10,
                 use_axis_cls_adapter: bool = False,
                 axis_cls_adapter_weight: float = 0.05,
                 axis_cls_adapter_start_epoch: int = 0,
                 axis_cls_adapter_warmup_full_epoch: int = -1,
                 axis_cls_adapter_gate_min: float = 0.50,
                 axis_cls_adapter_use_reg_context: bool = True,
                 use_axis_geometry_adapter: bool = False,
                 axis_geometry_adapter_weight: float = 0.10,
                 axis_geometry_adapter_start_epoch: int = 0,
                 axis_geometry_adapter_use_quality_gate: bool = False,
                 axis_geometry_adapter_gate_min: float = 0.35,
                 axis_geometry_adapter_gate_mode: str = 'learned',
                 axis_geometry_adapter_warmup_full_epoch: int = -1,
                 axis_geometry_adapter_aspect_gate: bool = False,
                 axis_geometry_adapter_aspect_thr: float = 2.0,
                 axis_geometry_adapter_aspect_slope: float = 1.5,
                 axis_geometry_adapter_aspect_min: float = 0.25,
                 use_plain_reg_adapter: bool = False,
                 plain_reg_adapter_hidden_channels: int = 1280,
                 plain_reg_adapter_layer_scale_init: float = 1e-3,
                 plain_reg_adapter_num_blocks: int = 1,
                 plain_reg_adapter_affect_centerness: bool = False,
                 use_pure_slot_adapter: bool = False,
                 pure_slot_hidden_channels: int = 512,
                 pure_slot_kernel_size: int = 5,
                 pure_slot_adapter_weight: float = 1.0,
                 pure_slot_start_epoch: int = 0,
                 pure_slot_warmup_full_epoch: int = -1,
                 pure_slot_residual_scale: float = 0.08,
                 pure_slot_gate_min: float = 0.50,
                 pure_slot_aspect_gate: bool = True,
                 pure_slot_aspect_thr: float = 2.0,
                 pure_slot_aspect_slope: float = 1.5,
                 pure_slot_aspect_min: float = 0.35,
                 pure_slot_affect_centerness: bool = True,
                 pure_slot_use_geometry_prior: bool = False,
                 pure_slot_geometry_prior_strength: float = 0.65,
                 pure_slot_role_aware_head: bool = False,
                 pure_slot_cls_residual_scale: float = 0.04,
                 pure_slot_ctr_residual_scale: float = 0.04,
                 pure_slot_cls_logit_scale: float = 0.0,
                 pure_slot_cls_logit_per_class: bool = False,
                 pure_slot_cls_logit_apply_to_score: bool = True,
                 pure_slot_cls_aux_loss_weight: float = 0.0,
                 pure_slot_cls_aux_neg_weight: float = 0.02,
                 pure_slot_ctr_logit_scale: float = 0.0,
                 pure_slot_ctr_logit_apply_to_score: bool = True,
                 pure_slot_ctr_aux_loss_weight: float = 0.0,
                 pure_slot_ctr_aux_neg_weight: float = 0.02,
                 pure_slot_ctr_aux_target_power: float = 1.0,
                 pure_slot_role_aux_loss_weight: float = 0.0,
                 pure_slot_role_entropy_weight: float = 0.0,
                 pure_slot_role_balance_weight: float = 0.0,
                 pure_slot_role_balance_target: Tuple[float, float, float] = (0.30, 0.45, 0.25),
                 use_horizontal_grid_token_adapter: bool = False,
                 grid_token_embed_dims: int = 64,
                 grid_token_num_heads: int = 4,
                 grid_token_num_layers: int = 1,
                 grid_token_ffn_dims: int = 128,
                 grid_token_adapter_hidden_channels: int = 768,
                 grid_token_layer_scale_init: float = 1e-3,
                 grid_token_dropout: float = 0.0,
                 grid_token_max_sequences_per_chunk: int = 4096,
                 grid_token_mode: str = 'horizontal_grid',
                 grid_token_axis_source: str = 'ar',
                 grid_token_boundary_num_candidates: int = 9,
                 grid_token_boundary_rho: float = 0.75,
                 grid_token_weak_boundary_loss_weight: float = 0.0,
                 grid_token_weak_boundary_tau: float = 0.2,
                 axis_head_distill: bool = False,
                 axis_head_distill_weight: float = 0.05,
                 axis_head_distill_min_delta: float = 0.01,
                 axis_head_distill_max_weight: float = 1.0,
                 axis_head_distill_use_quality: bool = True,
                 axis_iou_mode: str = 'xyxy',
                 axis_residual_consistency: bool = False,
                 axis_residual_consistency_weight: float = 0.05,
                 axis_k1_token_consistency: bool = False,
                 axis_k1_segment_consistency_weight: float = 0.04,
                 axis_k1_boundary_consistency_weight: float = 0.02,
                 axis_k1_quality_consistency_weight: float = 0.03,
                 axis_k1_flip_reverse_segments: bool = True,
                 axis_k2_ws_condition: bool = False,
                 axis_k2_ws_condition_weight: float = 0.05,
                 axis_k2_center_weight: float = 1.0,
                 axis_k2_wh_weight: float = 1.0,
                 axis_k2_angle_weight: float = 1.0,
                 axis_k2_quality_power: float = 1.0,
                 axis_k2_delta_margin: float = 0.01,
                 axis_k2_delta_scale: float = 0.08,
                 axis_k2_min_weight: float = 0.0,
                 axis_k3_short_axis_condition: bool = False,
                 axis_k3_short_axis_weight: float = 0.04,
                 axis_k3_minor_center_weight: float = 1.0,
                 axis_k3_minor_wh_weight: float = 1.0,
                 axis_k3_quality_power: float = 1.0,
                 axis_k3_delta_margin: float = 0.0,
                 axis_k3_delta_scale: float = 0.10,
                 axis_k3_min_weight: float = 0.0,
                 axis_k5_boundary_quality: bool = False,
                 axis_k5_boundary_quality_scale: float = 2.0,
                 axis_k6_geometry_consistent_weight: bool = False,
                 axis_k6_uncertainty_scale: float = 2.0,
                 axis_k6_min_weight: float = 0.25,
                 axis_k7_decoupled_residual: bool = False,
                 axis_k7_decoupled_weight: float = 0.04,
                 axis_k7_major_weight: float = 0.8,
                 axis_k7_minor_weight: float = 0.8,
                 axis_k7_parallel_center_weight: float = 0.4,
                 axis_k7_perp_center_weight: float = 0.4,
                 loss_axis_teacher: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.2, beta=0.1),
                 loss_axis_view: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.2, beta=0.1),
                 loss_axis_distill: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.1, beta=0.1),
                 loss_axis_vote: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.05, beta=0.1),
                 loss_axis_center: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.05, beta=0.05),
                 loss_axis_wh: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.05, beta=0.05),
                 loss_axis_quality: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.025, beta=0.05),
                 loss_axis_score_quality: ConfigType = dict(
                     type='mmdet.SmoothL1Loss', loss_weight=0.015, beta=0.05),
                 **kwargs):
        object.__setattr__(self, '_pre_use_geometry_quality_head', bool(use_geometry_quality_head))
        object.__setattr__(self, '_pre_use_axis_geometry_adapter', bool(use_axis_geometry_adapter))
        object.__setattr__(self, '_pre_use_axis_cls_adapter', bool(use_axis_cls_adapter))
        object.__setattr__(self, '_pre_use_r8_detached_objectness', bool(use_r8_detached_objectness))
        object.__setattr__(self, '_pre_use_axis_recall_objectness', bool(use_axis_recall_objectness))
        object.__setattr__(self, '_pre_use_axis_slotsat_recall_scorer', bool(use_axis_slotsat_recall_scorer))
        object.__setattr__(self, '_pre_use_axis_candidate_quality', bool(use_axis_candidate_quality))
        object.__setattr__(self, '_pre_axis_cls_adapter_use_reg_context', bool(axis_cls_adapter_use_reg_context))
        object.__setattr__(
            self, '_pre_axis_geometry_adapter_gate_mode',
            str(axis_geometry_adapter_gate_mode))
        object.__setattr__(self, '_pre_use_plain_reg_adapter', bool(use_plain_reg_adapter))
        object.__setattr__(
            self, '_pre_plain_reg_adapter_hidden_channels',
            int(plain_reg_adapter_hidden_channels))
        object.__setattr__(
            self, '_pre_plain_reg_adapter_layer_scale_init',
            float(plain_reg_adapter_layer_scale_init))
        object.__setattr__(
            self, '_pre_plain_reg_adapter_num_blocks',
            int(plain_reg_adapter_num_blocks))
        object.__setattr__(self, '_pre_use_pure_slot_adapter', bool(use_pure_slot_adapter))
        object.__setattr__(
            self, '_pre_pure_slot_hidden_channels',
            int(pure_slot_hidden_channels))
        object.__setattr__(
            self, '_pre_pure_slot_kernel_size',
            int(pure_slot_kernel_size))
        object.__setattr__(
            self, '_pre_pure_slot_adapter_weight',
            float(pure_slot_adapter_weight))
        object.__setattr__(
            self, '_pre_pure_slot_start_epoch',
            int(pure_slot_start_epoch))
        object.__setattr__(
            self, '_pre_pure_slot_warmup_full_epoch',
            int(pure_slot_warmup_full_epoch))
        object.__setattr__(
            self, '_pre_pure_slot_residual_scale',
            float(pure_slot_residual_scale))
        object.__setattr__(
            self, '_pre_pure_slot_gate_min',
            float(pure_slot_gate_min))
        object.__setattr__(
            self, '_pre_pure_slot_aspect_gate',
            bool(pure_slot_aspect_gate))
        object.__setattr__(
            self, '_pre_pure_slot_aspect_thr',
            float(pure_slot_aspect_thr))
        object.__setattr__(
            self, '_pre_pure_slot_aspect_slope',
            float(pure_slot_aspect_slope))
        object.__setattr__(
            self, '_pre_pure_slot_aspect_min',
            float(pure_slot_aspect_min))
        object.__setattr__(
            self, '_pre_pure_slot_affect_centerness',
            bool(pure_slot_affect_centerness))
        object.__setattr__(
            self, '_pre_pure_slot_use_geometry_prior',
            bool(pure_slot_use_geometry_prior))
        object.__setattr__(
            self, '_pre_pure_slot_geometry_prior_strength',
            float(pure_slot_geometry_prior_strength))
        object.__setattr__(
            self, '_pre_pure_slot_role_aware_head',
            bool(pure_slot_role_aware_head))
        object.__setattr__(
            self, '_pre_pure_slot_cls_residual_scale',
            float(pure_slot_cls_residual_scale))
        object.__setattr__(
            self, '_pre_pure_slot_ctr_residual_scale',
            float(pure_slot_ctr_residual_scale))
        object.__setattr__(
            self, '_pre_pure_slot_cls_logit_scale',
            float(pure_slot_cls_logit_scale))
        object.__setattr__(
            self, '_pre_pure_slot_cls_logit_per_class',
            bool(pure_slot_cls_logit_per_class))
        object.__setattr__(
            self, '_pre_pure_slot_cls_logit_apply_to_score',
            bool(pure_slot_cls_logit_apply_to_score))
        object.__setattr__(
            self, '_pre_pure_slot_cls_aux_loss_weight',
            float(pure_slot_cls_aux_loss_weight))
        object.__setattr__(
            self, '_pre_pure_slot_cls_aux_neg_weight',
            float(pure_slot_cls_aux_neg_weight))
        object.__setattr__(
            self, '_pre_pure_slot_ctr_logit_scale',
            float(pure_slot_ctr_logit_scale))
        object.__setattr__(
            self, '_pre_pure_slot_ctr_logit_apply_to_score',
            bool(pure_slot_ctr_logit_apply_to_score))
        object.__setattr__(
            self, '_pre_pure_slot_ctr_aux_loss_weight',
            float(pure_slot_ctr_aux_loss_weight))
        object.__setattr__(
            self, '_pre_pure_slot_ctr_aux_neg_weight',
            float(pure_slot_ctr_aux_neg_weight))
        object.__setattr__(
            self, '_pre_pure_slot_ctr_aux_target_power',
            float(pure_slot_ctr_aux_target_power))
        object.__setattr__(
            self, '_pre_pure_slot_role_aux_loss_weight',
            float(pure_slot_role_aux_loss_weight))
        object.__setattr__(
            self, '_pre_pure_slot_role_entropy_weight',
            float(pure_slot_role_entropy_weight))
        object.__setattr__(
            self, '_pre_pure_slot_role_balance_weight',
            float(pure_slot_role_balance_weight))
        object.__setattr__(
            self, '_pre_pure_slot_role_balance_target',
            tuple(pure_slot_role_balance_target))
        object.__setattr__(self, '_pre_use_horizontal_grid_token_adapter', bool(use_horizontal_grid_token_adapter))
        object.__setattr__(self, '_pre_grid_token_embed_dims', int(grid_token_embed_dims))
        object.__setattr__(self, '_pre_grid_token_num_heads', int(grid_token_num_heads))
        object.__setattr__(self, '_pre_grid_token_num_layers', int(grid_token_num_layers))
        object.__setattr__(self, '_pre_grid_token_ffn_dims', int(grid_token_ffn_dims))
        object.__setattr__(self, '_pre_grid_token_adapter_hidden_channels', int(grid_token_adapter_hidden_channels))
        object.__setattr__(self, '_pre_grid_token_layer_scale_init', float(grid_token_layer_scale_init))
        object.__setattr__(self, '_pre_grid_token_dropout', float(grid_token_dropout))
        object.__setattr__(self, '_pre_grid_token_max_sequences_per_chunk', int(grid_token_max_sequences_per_chunk))
        object.__setattr__(self, '_pre_grid_token_mode', str(grid_token_mode))
        object.__setattr__(self, '_pre_grid_token_axis_source', str(grid_token_axis_source))
        object.__setattr__(self, '_pre_grid_token_boundary_num_candidates', int(grid_token_boundary_num_candidates))
        object.__setattr__(self, '_pre_grid_token_boundary_rho', float(grid_token_boundary_rho))
        object.__setattr__(
            self, '_pre_grid_token_weak_boundary_loss_weight',
            float(grid_token_weak_boundary_loss_weight))
        object.__setattr__(self, '_pre_grid_token_weak_boundary_tau', float(grid_token_weak_boundary_tau))
        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            angle_version=angle_version,
            use_hbbox_loss=use_hbbox_loss,
            scale_angle=scale_angle,
            angle_coder=angle_coder,
            h_bbox_coder=h_bbox_coder,
            bbox_coder=bbox_coder,
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            loss_centerness=loss_centerness,
            loss_angle=loss_angle,
            **kwargs)

        self.loss_symmetry_ss = MODELS.build(loss_symmetry_ss)
        self.rotation_agnostic_classes = rotation_agnostic_classes
        self.agnostic_resize_classes = agnostic_resize_classes
        self.use_circumiou_loss = use_circumiou_loss
        self.use_standalone_angle = use_standalone_angle
        self.use_reweighted_loss_bbox = use_reweighted_loss_bbox
        self.use_ar_ss = use_ar_ss
        self.use_ar_residual_ws = use_ar_residual_ws
        self.use_ar_self_supervised = bool(use_ar_self_supervised)
        self.ar_keep_original_symmetry = bool(ar_keep_original_symmetry)
        self.ar_aux_loss_weight = float(ar_aux_loss_weight)
        self.ar_ws_start_epoch = int(ar_ws_start_epoch)
        self.ar_residual_weight_schedule = ar_residual_weight_schedule or []
        self.ar_detach_angle_from_bbox = bool(ar_detach_angle_from_bbox)
        self.use_ar_quality_weight = use_ar_quality_weight
        self.ar_quality_weight_min = float(ar_quality_weight_min)
        self.ar_quality_thr = ar_quality_thr
        self.use_ar_aux_loss = bool(use_ar_aux_loss)
        self.ar_aux_quality_weight_min = float(ar_aux_quality_weight_min)
        self.ar_aux_consistency_thr_deg = float(ar_aux_consistency_thr_deg)
        self.ar_aux_aspect_thr = float(ar_aux_aspect_thr)
        self.loss_ar_ss = MODELS.build(loss_ar_ss)
        self.loss_ar_res_view = MODELS.build(loss_ar_res_view)
        self.loss_ar_aux = MODELS.build(loss_ar_aux)
        self.use_axis_token_transformer = bool(use_axis_token_transformer)
        self.axis_start_epoch = int(axis_start_epoch)
        self.axis_weight_schedule = axis_weight_schedule or []
        self.axis_use_adaptive_segments = bool(axis_use_adaptive_segments)
        self.axis_min_active_segments = int(axis_min_active_segments)
        self.axis_min_area_feat = float(axis_min_area_feat)
        self.axis_min_major_len_feat = float(axis_min_major_len_feat)
        self.axis_aspect_thr_1 = float(axis_aspect_thr_1)
        self.axis_aspect_thr_3 = float(axis_aspect_thr_3)
        self.axis_aspect_thr_5 = float(axis_aspect_thr_5)
        self.axis_sampling_mode = str(axis_sampling_mode)
        self.axis_pred_sampling_start_epoch = int(axis_pred_sampling_start_epoch)
        self.axis_pred_sampling_full_epoch = int(axis_pred_sampling_full_epoch)
        self.axis_mid_teacher_prob = float(axis_mid_teacher_prob)
        self.axis_use_reliability_weight = bool(axis_use_reliability_weight)
        self.axis_reliability_area_tau = float(axis_reliability_area_tau)
        self.axis_reliability_major_tau = float(axis_reliability_major_tau)
        self.axis_reliability_aspect_tau = float(axis_reliability_aspect_tau)
        self.axis_teacher_weight_min = float(axis_teacher_weight_min)
        self.axis_loss_weight_min = float(axis_loss_weight_min)
        self.axis_vote_weight_min = float(axis_vote_weight_min)
        self.axis_vote_reliability_power = float(axis_vote_reliability_power)
        self.axis_soft_active_segments = bool(axis_soft_active_segments)
        self.use_axis_refine_head = bool(use_axis_refine_head)
        self.axis_refine_detach_geometry = bool(axis_refine_detach_geometry)
        self.axis_refine_align_centerness = bool(axis_refine_align_centerness)
        self.use_geometry_quality_head = bool(use_geometry_quality_head)
        self.geometry_quality_score_gamma = float(geometry_quality_score_gamma)
        self.geometry_quality_score_eps = float(geometry_quality_score_eps)
        self.geometry_quality_score_mode = str(geometry_quality_score_mode)
        self.geometry_quality_residual_alpha = float(geometry_quality_residual_alpha)
        self.geometry_quality_residual_beta = float(geometry_quality_residual_beta)
        self.geometry_quality_residual_center = float(geometry_quality_residual_center)
        self.geometry_quality_calib_min = float(geometry_quality_calib_min)
        self.geometry_quality_calib_max = float(geometry_quality_calib_max)
        self.use_geometry_aware_cls_weight = bool(use_geometry_aware_cls_weight)
        self.geometry_cls_quality_lambda = float(geometry_cls_quality_lambda)
        self.geometry_cls_quality_min = float(geometry_cls_quality_min)
        self.geometry_cls_quality_power = float(geometry_cls_quality_power)
        self.geometry_cls_use_centerness = bool(geometry_cls_use_centerness)
        self.use_geometry_positive_reweight = bool(use_geometry_positive_reweight)
        self.geometry_pos_weight_min = float(geometry_pos_weight_min)
        self.geometry_pos_weight_power = float(geometry_pos_weight_power)
        self.geometry_pos_reweight_bbox = bool(geometry_pos_reweight_bbox)
        self.geometry_pos_reweight_ss = bool(geometry_pos_reweight_ss)
        self.geometry_pos_reweight_axis = bool(geometry_pos_reweight_axis)
        self.use_axis_boundary_refine = bool(use_axis_boundary_refine)
        self.axis_boundary_target_weight = float(axis_boundary_target_weight)
        self.axis_use_uncertainty_gate = bool(axis_use_uncertainty_gate)
        self.axis_gate_min = float(axis_gate_min)
        self.axis_gate_max = float(axis_gate_max)
        self.axis_gate_center = float(axis_gate_center)
        self.axis_gate_scale = float(axis_gate_scale)
        self.axis_uncertainty_boundary_weight = float(axis_uncertainty_boundary_weight)
        self.axis_uncertainty_aspect_weight = float(axis_uncertainty_aspect_weight)
        self.axis_uncertainty_quality_weight = float(axis_uncertainty_quality_weight)
        self.axis_use_refined_box_loss = bool(axis_use_refined_box_loss)
        self.axis_refined_box_loss_weight = float(axis_refined_box_loss_weight)
        self.axis_quality_target_mode = str(axis_quality_target_mode)
        self.axis_use_quality_soft_fusion_loss = bool(axis_use_quality_soft_fusion_loss)
        self.axis_quality_soft_fusion_loss_weight = float(axis_quality_soft_fusion_loss_weight)
        self.axis_quality_fusion_min = float(axis_quality_fusion_min)
        self.axis_quality_fusion_max = float(axis_quality_fusion_max)
        self.axis_quality_delta_margin = float(axis_quality_delta_margin)
        self.axis_quality_delta_scale = float(axis_quality_delta_scale)
        self.axis_quality_iou_binary_thr = float(axis_quality_iou_binary_thr)
        self.axis_quality_iou_binary_tau = float(axis_quality_iou_binary_tau)
        self.axis_use_base_iou_protect = bool(axis_use_base_iou_protect)
        self.axis_base_iou_protect_thr = float(axis_base_iou_protect_thr)
        self.axis_base_iou_protect_tau = float(axis_base_iou_protect_tau)
        self.axis_base_iou_protect_min = float(axis_base_iou_protect_min)
        self.axis_base_iou_protect_quality_min = float(axis_base_iou_protect_quality_min)
        self.axis_base_iou_identity_weight = float(axis_base_iou_identity_weight)
        self.axis_base_iou_identity_target_blend = float(axis_base_iou_identity_target_blend)
        self.axis_residual_lambda_max = float(axis_residual_lambda_max)
        self.axis_inference_refine = bool(axis_inference_refine)
        self.axis_inference_fusion_mode = str(axis_inference_fusion_mode)
        self.axis_inference_score_with_quality = bool(axis_inference_score_with_quality)
        self.axis_inference_quality_power = float(axis_inference_quality_power)
        self.axis_inference_quality_min = float(axis_inference_quality_min)
        self.axis_inference_quality_max = float(axis_inference_quality_max)
        self.axis_inference_score_guard_low = float(axis_inference_score_guard_low)
        self.axis_inference_score_guard_high = float(axis_inference_score_guard_high)
        self.axis_inference_score_guard_min = float(axis_inference_score_guard_min)
        self.axis_inference_score_guard_power = float(axis_inference_score_guard_power)
        self.axis_inference_refine_topk = int(axis_inference_refine_topk)
        self.axis_inference_refine_score_low = float(axis_inference_refine_score_low)
        self.axis_inference_refine_score_high = float(axis_inference_refine_score_high)
        self.axis_inference_refine_min_aspect = float(axis_inference_refine_min_aspect)
        self.axis_recall_preserve_score = bool(axis_recall_preserve_score)
        self.axis_recall_score_floor = float(axis_recall_score_floor)
        self.axis_recall_score_floor_max = float(axis_recall_score_floor_max)
        self.axis_recall_quality_thr = float(axis_recall_quality_thr)
        self.axis_recall_quality_tau = float(axis_recall_quality_tau)
        self.axis_recall_aspect_thr = float(axis_recall_aspect_thr)
        self.axis_recall_aspect_tau = float(axis_recall_aspect_tau)
        self.axis_recall_min_gate = float(axis_recall_min_gate)
        self.axis_recall_use_sat_quality = bool(axis_recall_use_sat_quality)
        self.axis_recall_sat_quality_blend = float(axis_recall_sat_quality_blend)
        self.axis_recall_slot_quality_blend = float(axis_recall_slot_quality_blend)
        self.axis_recall_fg_purity_blend = float(axis_recall_fg_purity_blend)
        self.axis_recall_bd_reliability_blend = float(axis_recall_bd_reliability_blend)
        self.axis_recall_slot_contrast_blend = float(axis_recall_slot_contrast_blend)
        self.axis_recall_slot_contrast_scale = float(axis_recall_slot_contrast_scale)
        self.axis_recall_quality_min_gate = float(axis_recall_quality_min_gate)
        self.use_axis_recall_objectness = bool(use_axis_recall_objectness)
        self.axis_recall_objectness_loss_weight = float(axis_recall_objectness_loss_weight)
        self.axis_recall_objectness_focal_gamma = float(axis_recall_objectness_focal_gamma)
        self.axis_recall_objectness_focal_alpha = float(axis_recall_objectness_focal_alpha)
        self.axis_recall_objectness_use_centerness_target = bool(axis_recall_objectness_use_centerness_target)
        self.axis_recall_objectness_score_gamma = float(axis_recall_objectness_score_gamma)
        self.axis_recall_objectness_gate_power = float(axis_recall_objectness_gate_power)
        self.use_axis_slotsat_recall_scorer = bool(use_axis_slotsat_recall_scorer)
        self.axis_slotsat_recall_loss_weight = float(axis_slotsat_recall_loss_weight)
        self.axis_slotsat_recall_score_blend = float(axis_slotsat_recall_score_blend)
        self.axis_slotsat_recall_detach_input = bool(axis_slotsat_recall_detach_input)
        self.axis_joint_quality_score_fusion = bool(axis_joint_quality_score_fusion)
        self.axis_joint_quality_score_blend = float(axis_joint_quality_score_blend)
        self.axis_joint_quality_score_power = float(axis_joint_quality_score_power)
        self.axis_joint_quality_score_min = float(axis_joint_quality_score_min)
        self.use_axis_candidate_quality = bool(use_axis_candidate_quality)
        self.axis_candidate_quality_loss_weight = float(axis_candidate_quality_loss_weight)
        self.axis_candidate_rank_loss_weight = float(axis_candidate_rank_loss_weight)
        self.axis_candidate_quality_score_gamma = float(axis_candidate_quality_score_gamma)
        self.axis_candidate_quality_direct_score = bool(axis_candidate_quality_direct_score)
        self.axis_candidate_quality_min_factor = float(axis_candidate_quality_min_factor)
        self.axis_candidate_quality_max_factor = float(axis_candidate_quality_max_factor)
        self.axis_candidate_quality_center = float(axis_candidate_quality_center)
        self.axis_candidate_quality_margin = float(axis_candidate_quality_margin)
        self.axis_candidate_quality_target_blend = float(axis_candidate_quality_target_blend)
        self.axis_uncertainty_weighted = bool(axis_uncertainty_weighted)
        self.axis_uncertainty_min_weight = float(axis_uncertainty_min_weight)
        self.axis_uncertainty_angle_scale = float(axis_uncertainty_angle_scale)
        self.axis_quality_center_scale = float(axis_quality_center_scale)
        self.axis_quality_wh_scale = float(axis_quality_wh_scale)
        self.axis_quality_angle_scale = float(axis_quality_angle_scale)
        self.axis_object_quality_target_blend = float(axis_object_quality_target_blend)
        self.axis_object_quality_target_min = float(axis_object_quality_target_min)
        self.axis_object_quality_loss_weight = float(axis_object_quality_loss_weight)
        self.axis_decoupled_slot_quality = bool(axis_decoupled_slot_quality)
        self.axis_fg_purity_loss_weight = float(axis_fg_purity_loss_weight)
        self.axis_bd_reliability_loss_weight = float(axis_bd_reliability_loss_weight)
        self.axis_fg_purity_score_blend = float(axis_fg_purity_score_blend)
        self.axis_bd_reliability_quality_blend = float(axis_bd_reliability_quality_blend)
        self.axis_fg_purity_target_min = float(axis_fg_purity_target_min)
        self.axis_bd_reliability_target_min = float(axis_bd_reliability_target_min)
        self.axis_region_slot_role_loss_weight = float(axis_region_slot_role_loss_weight)
        self.axis_region_slot_quality_loss_weight = float(axis_region_slot_quality_loss_weight)
        self.axis_region_slot_quality_score_blend = float(axis_region_slot_quality_score_blend)
        self.axis_slot_reliability_blend = float(axis_slot_reliability_blend)
        self.axis_slot_reliability_min = float(axis_slot_reliability_min)
        self.axis_slot_reliability_source = str(axis_slot_reliability_source)
        self.use_r8_detached_objectness = bool(use_r8_detached_objectness)
        self.r8_objectness_loss_weight = float(r8_objectness_loss_weight)
        self.r8_objectness_focal_gamma = float(r8_objectness_focal_gamma)
        self.r8_objectness_focal_alpha = float(r8_objectness_focal_alpha)
        self.r8_objectness_use_centerness_target = bool(r8_objectness_use_centerness_target)
        self.r8_objectness_score_gamma = float(r8_objectness_score_gamma)
        self.r8_objectness_score_min = float(r8_objectness_score_min)
        self.r8_objectness_score_max = float(r8_objectness_score_max)
        self.use_axis_cls_adapter = bool(use_axis_cls_adapter)
        self.axis_cls_adapter_weight = float(axis_cls_adapter_weight)
        self.axis_cls_adapter_start_epoch = int(axis_cls_adapter_start_epoch)
        self.axis_cls_adapter_warmup_full_epoch = int(axis_cls_adapter_warmup_full_epoch)
        self.axis_cls_adapter_gate_min = float(axis_cls_adapter_gate_min)
        self.axis_cls_adapter_use_reg_context = bool(axis_cls_adapter_use_reg_context)
        self.use_axis_geometry_adapter = bool(use_axis_geometry_adapter)
        self.axis_geometry_adapter_weight = float(axis_geometry_adapter_weight)
        self.axis_geometry_adapter_start_epoch = int(axis_geometry_adapter_start_epoch)
        self.axis_geometry_adapter_use_quality_gate = bool(axis_geometry_adapter_use_quality_gate)
        self.axis_geometry_adapter_gate_min = float(axis_geometry_adapter_gate_min)
        self.axis_geometry_adapter_gate_mode = str(axis_geometry_adapter_gate_mode)
        self.axis_geometry_adapter_warmup_full_epoch = int(axis_geometry_adapter_warmup_full_epoch)
        self.axis_geometry_adapter_aspect_gate = bool(axis_geometry_adapter_aspect_gate)
        self.axis_geometry_adapter_aspect_thr = float(axis_geometry_adapter_aspect_thr)
        self.axis_geometry_adapter_aspect_slope = float(axis_geometry_adapter_aspect_slope)
        self.axis_geometry_adapter_aspect_min = float(axis_geometry_adapter_aspect_min)
        self.use_plain_reg_adapter = bool(use_plain_reg_adapter)
        self.plain_reg_adapter_hidden_channels = int(plain_reg_adapter_hidden_channels)
        self.plain_reg_adapter_layer_scale_init = float(plain_reg_adapter_layer_scale_init)
        self.plain_reg_adapter_num_blocks = int(plain_reg_adapter_num_blocks)
        self.plain_reg_adapter_affect_centerness = bool(plain_reg_adapter_affect_centerness)
        self.use_pure_slot_adapter = bool(use_pure_slot_adapter)
        self.pure_slot_hidden_channels = int(pure_slot_hidden_channels)
        self.pure_slot_kernel_size = int(pure_slot_kernel_size)
        self.pure_slot_adapter_weight = float(pure_slot_adapter_weight)
        self.pure_slot_start_epoch = int(pure_slot_start_epoch)
        self.pure_slot_warmup_full_epoch = int(pure_slot_warmup_full_epoch)
        self.pure_slot_residual_scale = float(pure_slot_residual_scale)
        self.pure_slot_gate_min = float(pure_slot_gate_min)
        self.pure_slot_aspect_gate = bool(pure_slot_aspect_gate)
        self.pure_slot_aspect_thr = float(pure_slot_aspect_thr)
        self.pure_slot_aspect_slope = float(pure_slot_aspect_slope)
        self.pure_slot_aspect_min = float(pure_slot_aspect_min)
        self.pure_slot_affect_centerness = bool(pure_slot_affect_centerness)
        self.pure_slot_use_geometry_prior = bool(pure_slot_use_geometry_prior)
        self.pure_slot_geometry_prior_strength = float(pure_slot_geometry_prior_strength)
        self.pure_slot_role_aware_head = bool(pure_slot_role_aware_head)
        self.pure_slot_cls_residual_scale = float(pure_slot_cls_residual_scale)
        self.pure_slot_ctr_residual_scale = float(pure_slot_ctr_residual_scale)
        self.pure_slot_cls_logit_scale = float(pure_slot_cls_logit_scale)
        self.pure_slot_cls_logit_per_class = bool(
            pure_slot_cls_logit_per_class)
        self.pure_slot_cls_logit_apply_to_score = bool(
            pure_slot_cls_logit_apply_to_score)
        self.pure_slot_cls_aux_loss_weight = float(pure_slot_cls_aux_loss_weight)
        self.pure_slot_cls_aux_neg_weight = float(pure_slot_cls_aux_neg_weight)
        self.pure_slot_ctr_logit_scale = float(pure_slot_ctr_logit_scale)
        self.pure_slot_ctr_logit_apply_to_score = bool(
            pure_slot_ctr_logit_apply_to_score)
        self.pure_slot_ctr_aux_loss_weight = float(pure_slot_ctr_aux_loss_weight)
        self.pure_slot_ctr_aux_neg_weight = float(pure_slot_ctr_aux_neg_weight)
        self.pure_slot_ctr_aux_target_power = float(pure_slot_ctr_aux_target_power)
        self.pure_slot_role_aux_loss_weight = float(pure_slot_role_aux_loss_weight)
        self.pure_slot_role_entropy_weight = float(pure_slot_role_entropy_weight)
        self.pure_slot_role_balance_weight = float(pure_slot_role_balance_weight)
        self.pure_slot_role_balance_target = tuple(pure_slot_role_balance_target)
        self.use_horizontal_grid_token_adapter = bool(use_horizontal_grid_token_adapter)
        self.grid_token_embed_dims = int(grid_token_embed_dims)
        self.grid_token_num_heads = int(grid_token_num_heads)
        self.grid_token_num_layers = int(grid_token_num_layers)
        self.grid_token_ffn_dims = int(grid_token_ffn_dims)
        self.grid_token_adapter_hidden_channels = int(grid_token_adapter_hidden_channels)
        self.grid_token_layer_scale_init = float(grid_token_layer_scale_init)
        self.grid_token_dropout = float(grid_token_dropout)
        self.grid_token_max_sequences_per_chunk = int(grid_token_max_sequences_per_chunk)
        self.grid_token_mode = str(grid_token_mode)
        self.grid_token_axis_source = str(grid_token_axis_source)
        self.grid_token_boundary_num_candidates = int(grid_token_boundary_num_candidates)
        self.grid_token_boundary_rho = float(grid_token_boundary_rho)
        self.grid_token_weak_boundary_loss_weight = float(grid_token_weak_boundary_loss_weight)
        self.grid_token_weak_boundary_tau = float(grid_token_weak_boundary_tau)
        self.axis_head_distill = bool(axis_head_distill)
        self.axis_head_distill_weight = float(axis_head_distill_weight)
        self.axis_head_distill_min_delta = float(axis_head_distill_min_delta)
        self.axis_head_distill_max_weight = float(axis_head_distill_max_weight)
        self.axis_head_distill_use_quality = bool(axis_head_distill_use_quality)
        self.axis_iou_mode = str(axis_iou_mode)
        self.axis_residual_consistency = bool(axis_residual_consistency)
        self.axis_residual_consistency_weight = float(axis_residual_consistency_weight)
        self.axis_k1_token_consistency = bool(axis_k1_token_consistency)
        self.axis_k1_segment_consistency_weight = float(axis_k1_segment_consistency_weight)
        self.axis_k1_boundary_consistency_weight = float(axis_k1_boundary_consistency_weight)
        self.axis_k1_quality_consistency_weight = float(axis_k1_quality_consistency_weight)
        self.axis_k1_flip_reverse_segments = bool(axis_k1_flip_reverse_segments)
        self.axis_k2_ws_condition = bool(axis_k2_ws_condition)
        self.axis_k2_ws_condition_weight = float(axis_k2_ws_condition_weight)
        self.axis_k2_center_weight = float(axis_k2_center_weight)
        self.axis_k2_wh_weight = float(axis_k2_wh_weight)
        self.axis_k2_angle_weight = float(axis_k2_angle_weight)
        self.axis_k2_quality_power = float(axis_k2_quality_power)
        self.axis_k2_delta_margin = float(axis_k2_delta_margin)
        self.axis_k2_delta_scale = float(axis_k2_delta_scale)
        self.axis_k2_min_weight = float(axis_k2_min_weight)
        self.axis_k3_short_axis_condition = bool(axis_k3_short_axis_condition)
        self.axis_k3_short_axis_weight = float(axis_k3_short_axis_weight)
        self.axis_k3_minor_center_weight = float(axis_k3_minor_center_weight)
        self.axis_k3_minor_wh_weight = float(axis_k3_minor_wh_weight)
        self.axis_k3_quality_power = float(axis_k3_quality_power)
        self.axis_k3_delta_margin = float(axis_k3_delta_margin)
        self.axis_k3_delta_scale = float(axis_k3_delta_scale)
        self.axis_k3_min_weight = float(axis_k3_min_weight)
        self.axis_k5_boundary_quality = bool(axis_k5_boundary_quality)
        self.axis_k5_boundary_quality_scale = float(axis_k5_boundary_quality_scale)
        self.axis_k6_geometry_consistent_weight = bool(axis_k6_geometry_consistent_weight)
        self.axis_k6_uncertainty_scale = float(axis_k6_uncertainty_scale)
        self.axis_k6_min_weight = float(axis_k6_min_weight)
        self.axis_k7_decoupled_residual = bool(axis_k7_decoupled_residual)
        self.axis_k7_decoupled_weight = float(axis_k7_decoupled_weight)
        self.axis_k7_major_weight = float(axis_k7_major_weight)
        self.axis_k7_minor_weight = float(axis_k7_minor_weight)
        self.axis_k7_parallel_center_weight = float(axis_k7_parallel_center_weight)
        self.axis_k7_perp_center_weight = float(axis_k7_perp_center_weight)
        self.axis_token_transformer = None
        if self.use_axis_token_transformer:
            axis_token_cfg = copy.deepcopy(axis_token_cfg)
            self.axis_token_transformer = SegmentedAxisTokenTransformer(
                in_channels=in_channels, **axis_token_cfg)
        self.loss_axis_teacher = MODELS.build(loss_axis_teacher)
        self.loss_axis_view = MODELS.build(loss_axis_view)
        self.loss_axis_distill = MODELS.build(loss_axis_distill)
        self.loss_axis_vote = MODELS.build(loss_axis_vote)
        self.loss_axis_center = MODELS.build(loss_axis_center)
        self.loss_axis_wh = MODELS.build(loss_axis_wh)
        self.loss_axis_quality = MODELS.build(loss_axis_quality)
        self.loss_axis_score_quality = MODELS.build(loss_axis_score_quality)
        self.loss_axis_boundary = MODELS.build(loss_axis_wh)
        self._cached_axis_feats = None
        self._cached_geometry_quality_preds = None
        self._cached_r8_objectness_preds = None
        self._cached_axis_recall_objectness_preds = None
        self._cached_axis_candidate_quality_preds = None

    def _init_layers(self):
        super()._init_layers()
        use_quality = getattr(self, '_pre_use_geometry_quality_head', False)
        use_axis_adapter = getattr(self, '_pre_use_axis_geometry_adapter', False)
        use_cls_adapter = getattr(self, '_pre_use_axis_cls_adapter', False)
        use_r8_objectness = getattr(self, '_pre_use_r8_detached_objectness', False)
        use_recall_objectness = getattr(self, '_pre_use_axis_recall_objectness', False)
        use_slotsat_recall = getattr(self, '_pre_use_axis_slotsat_recall_scorer', False)
        use_candidate_quality = getattr(self, '_pre_use_axis_candidate_quality', False)
        gate_mode = getattr(self, '_pre_axis_geometry_adapter_gate_mode', 'learned')
        use_plain_adapter = getattr(self, '_pre_use_plain_reg_adapter', False)
        use_pure_slot_adapter = getattr(self, '_pre_use_pure_slot_adapter', False)

        if use_quality or (use_axis_adapter and gate_mode == 'geometry_quality'):
            self.conv_geometry_quality = nn.Conv2d(self.in_channels, 1, 3, padding=1)
        else:
            self.conv_geometry_quality = None

        if use_r8_objectness:
            self.conv_r8_objectness = nn.Conv2d(self.in_channels, 1, 3, padding=1)
            nn.init.zeros_(self.conv_r8_objectness.weight)
            nn.init.zeros_(self.conv_r8_objectness.bias)
        else:
            self.conv_r8_objectness = None

        if use_recall_objectness:
            self.conv_axis_recall_objectness = nn.Conv2d(self.in_channels, 1, 3, padding=1)
            nn.init.zeros_(self.conv_axis_recall_objectness.weight)
            nn.init.zeros_(self.conv_axis_recall_objectness.bias)
        else:
            self.conv_axis_recall_objectness = None

        if use_slotsat_recall:
            self.axis_slotsat_recall_scorer = nn.Sequential(
                nn.LayerNorm(8),
                nn.Linear(8, 32),
                nn.GELU(),
                nn.Linear(32, 1))
            nn.init.zeros_(self.axis_slotsat_recall_scorer[-1].weight)
            nn.init.zeros_(self.axis_slotsat_recall_scorer[-1].bias)
        else:
            self.axis_slotsat_recall_scorer = None

        if use_candidate_quality:
            self.conv_axis_candidate_quality = nn.Sequential(
                nn.Conv2d(self.in_channels, self.feat_channels, 3, padding=1),
                nn.GroupNorm(32, self.feat_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.feat_channels, 1, 1))
            nn.init.zeros_(self.conv_axis_candidate_quality[-1].weight)
            nn.init.zeros_(self.conv_axis_candidate_quality[-1].bias)
        else:
            self.conv_axis_candidate_quality = None

        if use_axis_adapter:
            self.axis_geometry_adapter = nn.Sequential(
                nn.Conv2d(self.feat_channels, self.feat_channels, 3, padding=1),
                nn.GroupNorm(32, self.feat_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.feat_channels, self.feat_channels, 1))
            self.axis_geometry_adapter_gate = nn.Conv2d(self.feat_channels, 1, 3, padding=1)
            nn.init.zeros_(self.axis_geometry_adapter[-1].weight)
            nn.init.zeros_(self.axis_geometry_adapter[-1].bias)
            nn.init.zeros_(self.axis_geometry_adapter_gate.weight)
            nn.init.zeros_(self.axis_geometry_adapter_gate.bias)
        else:
            self.axis_geometry_adapter = None
            self.axis_geometry_adapter_gate = None

        if use_cls_adapter:
            cls_in_channels = self.feat_channels * 2 if getattr(
                self, '_pre_axis_cls_adapter_use_reg_context', True) else self.feat_channels
            self.axis_cls_adapter = nn.Sequential(
                nn.Conv2d(cls_in_channels, self.feat_channels, 3, padding=1),
                nn.GroupNorm(32, self.feat_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.feat_channels, self.feat_channels, 1))
            self.axis_cls_adapter_gate = nn.Conv2d(cls_in_channels, 1, 3, padding=1)
            nn.init.zeros_(self.axis_cls_adapter[-1].weight)
            nn.init.zeros_(self.axis_cls_adapter[-1].bias)
            nn.init.zeros_(self.axis_cls_adapter_gate.weight)
            nn.init.zeros_(self.axis_cls_adapter_gate.bias)
        else:
            self.axis_cls_adapter = None
            self.axis_cls_adapter_gate = None

        if use_plain_adapter:
            self.plain_reg_adapter = PlainRegAdapter(
                self.feat_channels,
                hidden_channels=getattr(
                    self, '_pre_plain_reg_adapter_hidden_channels', 1280),
                layer_scale_init=getattr(
                    self, '_pre_plain_reg_adapter_layer_scale_init', 1e-3),
                num_blocks=getattr(
                    self, '_pre_plain_reg_adapter_num_blocks', 1))
        else:
            self.plain_reg_adapter = None

        if use_pure_slot_adapter:
            self.pure_slot_adapter = PureSlotRegAdapter(
                self.feat_channels,
                hidden_channels=getattr(
                    self, '_pre_pure_slot_hidden_channels', 512),
                kernel_size=getattr(
                    self, '_pre_pure_slot_kernel_size', 5),
                residual_scale=getattr(
                    self, '_pre_pure_slot_residual_scale', 0.08),
                gate_min=getattr(
                    self, '_pre_pure_slot_gate_min', 0.50),
                aspect_gate=getattr(
                    self, '_pre_pure_slot_aspect_gate', True),
                aspect_thr=getattr(
                    self, '_pre_pure_slot_aspect_thr', 2.0),
                aspect_slope=getattr(
                    self, '_pre_pure_slot_aspect_slope', 1.5),
                aspect_min=getattr(
                    self, '_pre_pure_slot_aspect_min', 0.35),
                affect_centerness=getattr(
                    self, '_pre_pure_slot_affect_centerness', True),
                use_geometry_prior=getattr(
                    self, '_pre_pure_slot_use_geometry_prior', False),
                geometry_prior_strength=getattr(
                    self, '_pre_pure_slot_geometry_prior_strength', 0.65),
                role_aware_head=getattr(
                    self, '_pre_pure_slot_role_aware_head', False),
                cls_residual_scale=getattr(
                    self, '_pre_pure_slot_cls_residual_scale', 0.04),
                ctr_residual_scale=getattr(
                    self, '_pre_pure_slot_ctr_residual_scale', 0.04),
                cls_logit_scale=getattr(
                    self, '_pre_pure_slot_cls_logit_scale', 0.0),
                cls_logit_channels=self.num_classes if getattr(
                    self, '_pre_pure_slot_cls_logit_per_class', False) else 1,
                ctr_logit_scale=getattr(
                    self, '_pre_pure_slot_ctr_logit_scale', 0.0),
                role_aux_loss_weight=getattr(
                    self, '_pre_pure_slot_role_aux_loss_weight', 0.0),
                role_entropy_weight=getattr(
                    self, '_pre_pure_slot_role_entropy_weight', 0.0),
                role_balance_weight=getattr(
                    self, '_pre_pure_slot_role_balance_weight', 0.0),
                role_balance_target=getattr(
                    self, '_pre_pure_slot_role_balance_target', (0.30, 0.45, 0.25)))
        else:
            self.pure_slot_adapter = None

        if getattr(self, '_pre_use_horizontal_grid_token_adapter', False):
            self.horizontal_grid_token_adapter = HorizontalGridTokenAdapter(
                self.feat_channels,
                embed_dims=getattr(self, '_pre_grid_token_embed_dims', 64),
                num_heads=getattr(self, '_pre_grid_token_num_heads', 4),
                num_layers=getattr(self, '_pre_grid_token_num_layers', 1),
                ffn_dims=getattr(self, '_pre_grid_token_ffn_dims', 128),
                adapter_hidden_channels=getattr(
                    self, '_pre_grid_token_adapter_hidden_channels', 768),
                num_levels=len(self.strides),
                layer_scale_init=getattr(
                    self, '_pre_grid_token_layer_scale_init', 1e-3),
                dropout=getattr(self, '_pre_grid_token_dropout', 0.0),
                max_sequences_per_chunk=getattr(
                    self, '_pre_grid_token_max_sequences_per_chunk', 4096),
                token_mode=getattr(self, '_pre_grid_token_mode', 'horizontal_grid'),
                axis_source=getattr(self, '_pre_grid_token_axis_source', 'ar'),
                boundary_num_candidates=getattr(
                    self, '_pre_grid_token_boundary_num_candidates', 9),
                boundary_rho=getattr(self, '_pre_grid_token_boundary_rho', 0.75),
                weak_boundary_loss_weight=getattr(
                    self, '_pre_grid_token_weak_boundary_loss_weight', 0.0),
                weak_boundary_tau=getattr(
                    self, '_pre_grid_token_weak_boundary_tau', 0.2))
        else:
            self.horizontal_grid_token_adapter = None

    def _postprocess_bbox_pred_for_grid(self, bbox_pred: Tensor, scale, stride: int) -> Tensor:
        bbox_pred = scale(bbox_pred).float()
        if self.norm_on_bbox:
            bbox_pred = bbox_pred.clamp(min=0)
            if self.training:
                bbox_pred = bbox_pred * float(stride)
            else:
                bbox_pred = bbox_pred * float(stride)
        else:
            bbox_pred = bbox_pred.exp()
        return bbox_pred

    def forward_single(self, x: Tensor, scale, stride: int, level_idx: int = 0) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        cls_feat = x
        reg_feat = x

        for cls_layer in self.cls_convs:
            cls_feat = cls_layer(cls_feat)

        for reg_layer in self.reg_convs:
            reg_feat = reg_layer(reg_feat)

        cls_adapter_weight = self._axis_cls_adapter_factor()
        if (self.use_axis_cls_adapter and self.axis_cls_adapter is not None and
                cls_adapter_weight > 0):
            if self.axis_cls_adapter_use_reg_context:
                cls_adapter_in = torch.cat([cls_feat, reg_feat.detach()], dim=1)
            else:
                cls_adapter_in = cls_feat
            cls_adapter = self.axis_cls_adapter(cls_adapter_in)
            cls_gate = torch.sigmoid(self.axis_cls_adapter_gate(cls_adapter_in))
            cls_gate = self.axis_cls_adapter_gate_min + (1.0 - self.axis_cls_adapter_gate_min) * cls_gate
            cls_feat = cls_feat + cls_adapter_weight * cls_adapter * cls_gate
        adapter_weight = self._axis_geometry_adapter_factor()
        adapter_active = (
            self.use_axis_geometry_adapter and self.axis_geometry_adapter is not None and
            adapter_weight > 0)
        if adapter_active:
            adapter = self.axis_geometry_adapter(reg_feat)
            if self.axis_geometry_adapter_use_quality_gate:
                if self.axis_geometry_adapter_gate_mode == 'geometry_quality':
                    gate = torch.sigmoid(self.conv_geometry_quality(reg_feat)).detach()
                else:
                    gate = torch.sigmoid(self.axis_geometry_adapter_gate(reg_feat))
                gate = self.axis_geometry_adapter_gate_min + (1.0 - self.axis_geometry_adapter_gate_min) * gate
                adapter = adapter * gate
            if self.axis_geometry_adapter_aspect_gate:
                adapter = adapter * self._axis_geometry_adapter_aspect_map(reg_feat, scale, stride)
            reg_feat = reg_feat + adapter_weight * adapter

        pre_slot_reg_feat = reg_feat
        if self.use_pure_slot_adapter and self.pure_slot_adapter is not None:
            slot_factor = self._pure_slot_adapter_factor()
            slot_aspect = None
            if self.pure_slot_adapter.aspect_gate:
                with torch.no_grad():
                    slot_bbox_dist = self._postprocess_bbox_pred_for_grid(
                        self.conv_reg(reg_feat), scale, stride)
                    slot_w = (slot_bbox_dist[:, 0:1] + slot_bbox_dist[:, 2:3]).clamp(min=1e-6)
                    slot_h = (slot_bbox_dist[:, 1:2] + slot_bbox_dist[:, 3:4]).clamp(min=1e-6)
                    slot_aspect = torch.maximum(slot_w / slot_h, slot_h / slot_w)
            slot_reg_feat, pure_slot_stats = self.pure_slot_adapter(reg_feat, slot_aspect)
            cls_delta = pure_slot_stats.pop('_cls_delta', None)
            ctr_delta = pure_slot_stats.pop('_ctr_delta', None)
            cls_logit_delta = pure_slot_stats.pop('_cls_logit_delta', None)
            ctr_logit_delta = pure_slot_stats.pop('_ctr_logit_delta', None)
            reg_feat = pre_slot_reg_feat + slot_factor * (slot_reg_feat - pre_slot_reg_feat)
            if cls_delta is not None:
                cls_feat = cls_feat + slot_factor * cls_delta
            if ctr_delta is not None:
                ctr_delta = slot_factor * ctr_delta
            if cls_logit_delta is not None:
                cls_logit_delta = slot_factor * cls_logit_delta
                self._pure_slot_cls_logit_deltas.append(cls_logit_delta)
            if ctr_logit_delta is not None:
                ctr_logit_delta = slot_factor * ctr_logit_delta
                self._pure_slot_ctr_logit_deltas.append(ctr_logit_delta)
            if 'delta' in pure_slot_stats:
                pure_slot_stats['delta'] = pure_slot_stats['delta'] * slot_factor
            pure_slot_stats['factor'] = reg_feat.new_tensor(slot_factor)
            self._pure_slot_stats.append(pure_slot_stats)

        bbox_reg_feat = reg_feat
        centerness_reg_feat = reg_feat
        if (self.use_pure_slot_adapter and self.pure_slot_adapter is not None and
                not self.pure_slot_adapter.affect_centerness):
            centerness_reg_feat = pre_slot_reg_feat
        elif (self.use_pure_slot_adapter and self.pure_slot_adapter is not None and
              'ctr_delta' in locals() and ctr_delta is not None):
            centerness_reg_feat = centerness_reg_feat + ctr_delta
        if self.use_plain_reg_adapter and self.plain_reg_adapter is not None:
            bbox_reg_feat = self.plain_reg_adapter(reg_feat)
            self._debug_last_plain_reg_input = reg_feat.detach()
            self._debug_last_plain_reg_output = bbox_reg_feat.detach()
            if self.plain_reg_adapter_affect_centerness:
                centerness_reg_feat = bbox_reg_feat

        if (self.use_horizontal_grid_token_adapter and
                self.horizontal_grid_token_adapter is not None):
            with torch.no_grad():
                grid_bbox_dist = self._postprocess_bbox_pred_for_grid(
                    self.conv_reg(reg_feat), scale, stride)
                grid_angle = None
                if getattr(self, 'grid_token_mode', 'horizontal_grid') != 'horizontal_grid':
                    grid_angle = self.conv_angle(reg_feat)
                    if self.is_scale_angle:
                        grid_angle = self.scale_angle(grid_angle).float()
                    angle_shape = grid_angle.shape
                    flat_angle = grid_angle.permute(0, 2, 3, 1).reshape(-1, angle_shape[1])
                    decoded_angle = self.angle_coder.decode(flat_angle, keepdim=True)
                    grid_angle = decoded_angle.reshape(
                        angle_shape[0], angle_shape[2], angle_shape[3], 1).permute(0, 3, 1, 2)
            bbox_reg_feat, grid_coords, grid_stats = self.horizontal_grid_token_adapter(
                reg_feat, grid_bbox_dist, stride, int(level_idx), angle_img=grid_angle)
            self._debug_last_grid_coords = grid_coords
            self._debug_last_grid_input = reg_feat.detach()
            self._debug_last_grid_output = bbox_reg_feat.detach()
            self._m2_grid_stats.append(grid_stats)

        cls_score = self.conv_cls(cls_feat)
        if (self.use_pure_slot_adapter and self.pure_slot_adapter is not None and
                self.pure_slot_cls_logit_apply_to_score and
                'cls_logit_delta' in locals() and cls_logit_delta is not None):
            cls_score = cls_score + cls_logit_delta
        bbox_pred = self.conv_reg(bbox_reg_feat)
        if self.centerness_on_reg:
            centerness = self.conv_centerness(centerness_reg_feat)
        else:
            centerness = self.conv_centerness(cls_feat)
        if (self.use_pure_slot_adapter and self.pure_slot_adapter is not None and
                self.pure_slot_ctr_logit_apply_to_score and
                'ctr_logit_delta' in locals() and ctr_logit_delta is not None):
            centerness = centerness + ctr_logit_delta
        bbox_pred = scale(bbox_pred).float()
        if self.norm_on_bbox:
            bbox_pred = bbox_pred.clamp(min=0)
            if not self.training:
                bbox_pred *= stride
        else:
            bbox_pred = bbox_pred.exp()
        angle_pred = self.conv_angle(bbox_reg_feat)
        if self.is_scale_angle:
            angle_pred = self.scale_angle(angle_pred).float()
        return cls_score, bbox_pred, angle_pred, centerness

    def forward(self, x: Tuple[Tensor, ...]) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]:
        if self.use_axis_token_transformer:
            self._cached_axis_feats = x
        self._m2_grid_stats = []
        self._pure_slot_stats = []
        self._pure_slot_cls_logit_deltas = []
        self._pure_slot_ctr_logit_deltas = []
        cls_scores, bbox_preds, angle_preds, centernesses = multi_apply(
            self.forward_single, x, self.scales, self.strides, list(range(len(x))))
        if self.use_r8_detached_objectness and self.conv_r8_objectness is not None:
            r8_objectness_preds = [self.conv_r8_objectness(feat.detach()) for feat in x]
            self._cached_r8_objectness_preds = r8_objectness_preds
            if (not self.training) and self.r8_objectness_score_gamma > 0:
                calibrated = []
                eps = self.geometry_quality_score_eps
                for centerness, obj_logit in zip(centernesses, r8_objectness_preds):
                    obj = obj_logit.sigmoid()
                    factor = (1.0 + self.r8_objectness_score_gamma * (obj - 0.5)).clamp(
                        min=self.r8_objectness_score_min,
                        max=self.r8_objectness_score_max)
                    score_factor = (centerness.sigmoid() * factor).clamp(min=eps, max=1.0 - eps)
                    calibrated.append(torch.logit(score_factor))
                centernesses = calibrated
        else:
            self._cached_r8_objectness_preds = None
        if self.use_axis_recall_objectness and self.conv_axis_recall_objectness is not None:
            recall_objectness_preds = [self.conv_axis_recall_objectness(feat) for feat in x]
            self._cached_axis_recall_objectness_preds = recall_objectness_preds
            if (not self.training) and self.axis_recall_objectness_score_gamma > 0:
                calibrated = []
                eps = self.geometry_quality_score_eps
                gamma = min(max(self.axis_recall_objectness_score_gamma, 0.0), 1.0)
                for centerness, obj_logit in zip(centernesses, recall_objectness_preds):
                    cent_prob = centerness.sigmoid()
                    obj_prob = obj_logit.sigmoid()
                    fused = torch.maximum(cent_prob, gamma * obj_prob + (1.0 - gamma) * cent_prob)
                    calibrated.append(torch.logit(fused.clamp(min=eps, max=1.0 - eps)))
                centernesses = calibrated
        else:
            self._cached_axis_recall_objectness_preds = None
        if self.use_axis_candidate_quality and self.conv_axis_candidate_quality is not None:
            candidate_quality_preds = [self.conv_axis_candidate_quality(feat) for feat in x]
            self._cached_axis_candidate_quality_preds = candidate_quality_preds
        else:
            self._cached_axis_candidate_quality_preds = None
        if not self.use_geometry_quality_head:
            self._cached_geometry_quality_preds = None
            return cls_scores, bbox_preds, angle_preds, centernesses

        geometry_quality_preds = [self.conv_geometry_quality(feat) for feat in x]
        self._cached_geometry_quality_preds = geometry_quality_preds
        if self.training or self.geometry_quality_score_gamma <= 0:
            return cls_scores, bbox_preds, angle_preds, centernesses

        calibrated_centernesses = []
        eps = self.geometry_quality_score_eps
        gamma = self.geometry_quality_score_gamma
        for centerness, quality_logit in zip(centernesses, geometry_quality_preds):
            base = centerness.sigmoid()
            quality = quality_logit.sigmoid().clamp(min=eps, max=1.0 - eps)
            if self.geometry_quality_score_mode == 'residual':
                factor = 1.0 + self.geometry_quality_residual_alpha * (
                    quality - self.geometry_quality_residual_center)
                factor = factor.clamp(
                    min=1.0 - self.geometry_quality_residual_beta,
                    max=1.0 + self.geometry_quality_residual_beta)
                calibrated = base * factor
            elif self.geometry_quality_score_mode == 'localization_preserved_residual':
                preserve = (1.0 - base.detach()).clamp(min=0.0, max=1.0).pow(gamma)
                factor = 1.0 + preserve * self.geometry_quality_residual_alpha * (
                    quality - self.geometry_quality_residual_center)
                factor = factor.clamp(
                    min=1.0 - self.geometry_quality_residual_beta,
                    max=1.0 + self.geometry_quality_residual_beta)
                calibrated = base * factor
            elif self.geometry_quality_score_mode == 'positive_residual':
                preserve = (1.0 - base.detach()).clamp(min=0.0, max=1.0).pow(gamma)
                denom = max(1.0 - self.geometry_quality_residual_center, eps)
                boost = (quality - self.geometry_quality_residual_center).clamp(min=0.0) / denom
                factor = 1.0 + preserve * self.geometry_quality_residual_alpha * boost
                factor = factor.clamp(
                    min=1.0,
                    max=1.0 + self.geometry_quality_residual_beta)
                calibrated = base * factor
            elif self.geometry_quality_score_mode == 'dual_quality_residual':
                alpha = min(max(gamma, 0.0), 1.0)
                fused_quality = (
                    base.detach().clamp(min=eps, max=1.0 - eps).pow(1.0 - alpha) *
                    quality.pow(alpha))
                factor = 1.0 + self.geometry_quality_residual_alpha * (
                    fused_quality - self.geometry_quality_residual_center)
                factor = factor.clamp(
                    min=1.0 - self.geometry_quality_residual_beta,
                    max=1.0 + self.geometry_quality_residual_beta)
                calibrated = base * factor
            elif self.geometry_quality_score_mode == 'geometric_mean':
                alpha = min(max(gamma, 0.0), 1.0)
                calibrated = base.clamp(min=eps, max=1.0 - eps).pow(1.0 - alpha) * quality.pow(alpha)
                calibrated = calibrated.clamp(
                    min=self.geometry_quality_calib_min,
                    max=self.geometry_quality_calib_max)
            elif self.geometry_quality_score_mode == 'bounded_power':
                factor = quality.pow(gamma).clamp(
                    min=self.geometry_quality_calib_min,
                    max=self.geometry_quality_calib_max)
                calibrated = base * factor
            else:
                calibrated = base * quality.pow(gamma)
            calibrated = calibrated.clamp(min=eps, max=1.0 - eps)
            calibrated_centernesses.append(torch.logit(calibrated))
        return cls_scores, bbox_preds, angle_preds, calibrated_centernesses

    def _current_epoch(self) -> int:
        try:
            return int(MessageHub.get_current_instance().get_info('epoch'))
        except Exception:
            return 0

    def _ar_residual_factor(self) -> float:
        factor = 1.0
        cur_epoch = self._current_epoch()
        for epoch, value in self.ar_residual_weight_schedule:
            if cur_epoch >= int(epoch):
                factor = float(value)
        return factor

    def _axis_residual_factor(self) -> float:
        factor = 1.0
        cur_epoch = self._current_epoch()
        for epoch, value in self.axis_weight_schedule:
            if cur_epoch >= int(epoch):
                factor = float(value)
        return factor

    def _axis_geometry_adapter_factor(self) -> float:
        if self.axis_geometry_adapter_weight <= 0:
            return 0.0
        cur_epoch = self._current_epoch()
        start = self.axis_geometry_adapter_start_epoch
        if cur_epoch < start:
            return 0.0
        full = self.axis_geometry_adapter_warmup_full_epoch
        if full < 0 or full <= start:
            return self.axis_geometry_adapter_weight
        progress = (cur_epoch - start) / max(float(full - start), 1.0)
        return self.axis_geometry_adapter_weight * max(0.0, min(1.0, progress))

    def _axis_cls_adapter_factor(self) -> float:
        if self.axis_cls_adapter_weight <= 0:
            return 0.0
        cur_epoch = self._current_epoch()
        start = self.axis_cls_adapter_start_epoch
        if cur_epoch < start:
            return 0.0
        full = self.axis_cls_adapter_warmup_full_epoch
        if full < 0 or full <= start:
            return self.axis_cls_adapter_weight
        progress = (cur_epoch - start) / max(float(full - start), 1.0)
        return self.axis_cls_adapter_weight * max(0.0, min(1.0, progress))

    def _pure_slot_adapter_factor(self) -> float:
        if self.pure_slot_adapter_weight <= 0:
            return 0.0
        cur_epoch = self._current_epoch()
        start = self.pure_slot_start_epoch
        if cur_epoch < start:
            return 0.0
        full = self.pure_slot_warmup_full_epoch
        if full < 0 or full <= start:
            return self.pure_slot_adapter_weight
        progress = (cur_epoch - start) / max(float(full - start), 1.0)
        return self.pure_slot_adapter_weight * max(0.0, min(1.0, progress))

    def _axis_geometry_adapter_aspect_map(self, reg_feat: Tensor, scale, stride: int) -> Tensor:
        with torch.no_grad():
            bbox_dist = self._postprocess_bbox_pred_for_grid(
                self.conv_reg(reg_feat), scale, stride)
            width = (bbox_dist[:, 0:1] + bbox_dist[:, 2:3]).clamp(min=1e-6)
            height = (bbox_dist[:, 1:2] + bbox_dist[:, 3:4]).clamp(min=1e-6)
            aspect = torch.maximum(width / height, height / width)
            gate = torch.sigmoid(
                self.axis_geometry_adapter_aspect_slope *
                (aspect - self.axis_geometry_adapter_aspect_thr))
            min_gate = self.axis_geometry_adapter_aspect_min
            return min_gate + (1.0 - min_gate) * gate

    def _axis_active_segments(self, wh: Tensor, level_ids: Tensor) -> Tensor:
        if not self.axis_use_adaptive_segments:
            return wh.new_full((wh.size(0),), self.axis_token_transformer.num_segments, dtype=torch.long)
        feat_strides = wh.new_tensor([
            1024.0 / max(float(feat.shape[-1]), 1.0)
            for feat in self._cached_axis_feats
        ])
        strides = feat_strides[level_ids.long().clamp(max=len(feat_strides) - 1)]
        major = wh.max(dim=-1).values / strides
        minor = wh.min(dim=-1).values.clamp(min=1.0) / strides
        area = major * minor
        aspect = major / minor.clamp(min=1e-6)
        active = torch.zeros_like(major, dtype=torch.long)
        valid = (area >= self.axis_min_area_feat) & (major >= self.axis_min_major_len_feat)
        active[valid & (aspect < self.axis_aspect_thr_1)] = 3
        active[valid & (aspect >= self.axis_aspect_thr_1) & (aspect < self.axis_aspect_thr_3)] = 5
        active[valid & (aspect >= self.axis_aspect_thr_3) & (aspect < self.axis_aspect_thr_5)] = 7
        active[valid & (aspect >= self.axis_aspect_thr_5)] = min(9, self.axis_token_transformer.num_segments)
        if self.axis_soft_active_segments or self.axis_min_active_segments > 0:
            active = active.clamp(min=max(1, self.axis_min_active_segments))
        return active.clamp(max=self.axis_token_transformer.num_segments)

    def _axis_sampling_angles(self, teacher: Tensor, pred: Tensor) -> Tensor:
        mode = self.axis_sampling_mode
        cur_epoch = self._current_epoch()
        pred = pred.detach()
        teacher = teacher.detach()
        if mode == 'teacher':
            return teacher
        if mode == 'pred':
            return pred
        if mode == 'closed_loop':
            if cur_epoch < self.axis_pred_sampling_start_epoch:
                return teacher
            if cur_epoch >= self.axis_pred_sampling_full_epoch:
                return pred
            use_teacher = torch.rand_like(teacher) < self.axis_mid_teacher_prob
            return torch.where(use_teacher, teacher, pred)
        if mode == 'mixed':
            use_teacher = torch.rand_like(teacher) < self.axis_mid_teacher_prob
            return torch.where(use_teacher, teacher, pred)
        return teacher

    def _axis_geometry_reliability(self, wh: Tensor, level_ids: Tensor) -> Tensor:
        if not self.axis_use_reliability_weight:
            return wh.new_ones((wh.size(0),))
        feat_strides = wh.new_tensor([
            1024.0 / max(float(feat.shape[-1]), 1.0)
            for feat in self._cached_axis_feats
        ])
        strides = feat_strides[level_ids.long().clamp(max=len(feat_strides) - 1)]
        major = wh.max(dim=-1).values / strides
        minor = wh.min(dim=-1).values.clamp(min=1.0) / strides
        area = major * minor
        aspect = major / minor.clamp(min=1e-6)
        area_rel = torch.sigmoid(
            (area - self.axis_min_area_feat) / max(self.axis_reliability_area_tau, 1e-6))
        major_rel = torch.sigmoid(
            (major - self.axis_min_major_len_feat) / max(self.axis_reliability_major_tau, 1e-6))
        aspect_rel = torch.sigmoid(
            (aspect - self.axis_aspect_thr_1) / max(self.axis_reliability_aspect_tau, 1e-6))
        return (area_rel * major_rel * aspect_rel).clamp(0, 1)


    def loss(self, x, batch_data_samples):
        self._cached_axis_feats = x
        return super().loss(x, batch_data_samples)

    @staticmethod
    def _mean_reduce(src, idx, bid, bmsk, tail_shape=()):
        out = torch.empty(*bid.shape, *tail_shape, device=src.device, dtype=src.dtype)
        return out.index_reduce_(0, idx, src, 'mean', include_self=False)[bmsk]

    @staticmethod
    def _xyxy_iou(pred: Tensor, target: Tensor) -> Tensor:
        lt = torch.maximum(pred[:, :2], target[:, :2])
        rb = torch.minimum(pred[:, 2:], target[:, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
        area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
        return inter / (area_p + area_t - inter).clamp(min=1e-6)

    def _axis_slotsat_recall_features(self, axis_out: Dict[str, Tensor],
                                       sat_quality: Tensor,
                                       wh: Tensor) -> Tensor:
        slot_device = sat_quality.device
        slot_dtype = sat_quality.dtype
        n = sat_quality.numel()

        def fetch(name: str, default: float) -> Tensor:
            value = axis_out.get(name, None) if isinstance(axis_out, dict) else None
            if value is None or value.numel() != n:
                return sat_quality.new_full((n,), float(default))
            return value.reshape(-1).to(device=slot_device, dtype=slot_dtype)

        wh = wh.to(device=slot_device, dtype=slot_dtype).clamp(min=1.0)
        aspect = wh.max(dim=-1).values / wh.min(dim=-1).values.clamp(min=1.0)
        log_aspect = torch.tanh(torch.log(aspect.clamp(min=1.0)) / 2.0)
        log_area = torch.tanh(torch.log((wh[:, 0] * wh[:, 1]).clamp(min=1.0)) / 8.0)
        contrast_scale = math.sqrt(float(max(self.feat_channels, 1)))
        fg_bg = torch.tanh(fetch('region_slot_fg_bg_contrast_vec', 0.0) / contrast_scale)
        bd_bg = torch.tanh(fetch('region_slot_bd_bg_contrast_vec', 0.0) / contrast_scale)
        features = torch.stack([
            sat_quality.reshape(-1).to(dtype=slot_dtype).clamp(0, 1),
            fetch('region_slot_quality', 0.5).clamp(0, 1),
            fetch('region_slot_fg_purity', 0.5).clamp(0, 1),
            fetch('region_slot_bd_reliability', 0.5).clamp(0, 1),
            fg_bg.clamp(-1, 1),
            bd_bg.clamp(-1, 1),
            log_aspect.clamp(-1, 1),
            log_area.clamp(-1, 1),
        ], dim=-1)
        if self.axis_slotsat_recall_detach_input:
            features = features.detach()
        return features

    def _axis_slotsat_recall_score(self, axis_out: Dict[str, Tensor],
                                   sat_quality: Tensor,
                                   wh: Tensor) -> Tensor:
        if (not self.use_axis_slotsat_recall_scorer or
                self.axis_slotsat_recall_scorer is None):
            return None
        features = self._axis_slotsat_recall_features(axis_out, sat_quality, wh)
        return self.axis_slotsat_recall_scorer(features).reshape(-1).sigmoid()

    def _axis_pair_iou(self, pred_rboxes: Tensor, target_rboxes: Tensor) -> Tensor:
        if self.axis_iou_mode == 'rotated':
            return box_iou_rotated(
                pred_rboxes.float(), target_rboxes.float(),
                aligned=True).to(pred_rboxes.dtype).clamp(min=0, max=1)
        return self._xyxy_iou(
            self.obb2xyxy(pred_rboxes), self.obb2xyxy(target_rboxes))

    def obb2xyxy(self, rbboxes):
        w = rbboxes[:, 2::5]
        h = rbboxes[:, 3::5]
        a = rbboxes[:, 4::5].detach()
        cosa = torch.cos(a).abs()
        sina = torch.sin(a).abs()
        hbbox_w = cosa * w + sina * h
        hbbox_h = sina * w + cosa * h
        dx = rbboxes[..., 0]
        dy = rbboxes[..., 1]
        dw = hbbox_w.reshape(-1)
        dh = hbbox_h.reshape(-1)
        x1 = dx - dw / 2
        y1 = dy - dh / 2
        x2 = dx + dw / 2
        y2 = dy + dh / 2
        return torch.stack((x1, y1, x2, y2), -1)

    def _axis_refine_from_boxes(self, base_rboxes: Tensor, level_ids: Tensor,
                                batch_inds: Tensor,
                                score_prior: Optional[Tensor] = None,
                                return_axis_out: bool = False) -> Tuple[Tensor, Tensor, Tensor]:
        """Run SAT on decoded boxes and return refined boxes plus quality.

        This is used only after top-k filtering during inference or for compact
        positive samples during training, so the extra transformer cost stays
        bounded by nms_pre/positive count.
        """
        if (not self.use_axis_token_transformer or self.axis_token_transformer is None or
                self._cached_axis_feats is None or base_rboxes.numel() == 0):
            quality = base_rboxes.new_ones((base_rboxes.size(0),))
            lam = base_rboxes.new_zeros((base_rboxes.size(0),))
            if return_axis_out:
                return base_rboxes, quality, lam, {}
            return base_rboxes, quality, lam
        centers = base_rboxes[:, :2]
        wh = base_rboxes[:, 2:4].abs().clamp(min=1.0)
        angles = base_rboxes[:, 4].detach()
        active_segments = self._axis_active_segments(wh, level_ids)
        axis_out = self.axis_token_transformer(
            self._cached_axis_feats, centers, wh, angles, batch_inds, level_ids,
            active_segments=active_segments.clamp(min=1))
        axis_quality = axis_out['axis_quality'].clamp(
            min=self.axis_inference_quality_min,
            max=self.axis_inference_quality_max)
        slot_rel_blend = min(max(self.axis_slot_reliability_blend, 0.0), 1.0)
        if slot_rel_blend > 0:
            slot_rel_terms = []
            slot_rel_source = self.axis_slot_reliability_source.lower()
            if slot_rel_source in ('object', 'both', 'max') and 'object_slot_quality' in axis_out:
                slot_rel_terms.append(axis_out['object_slot_quality'].reshape(-1).detach().clamp(0, 1))
            if slot_rel_source in ('region', 'both', 'max') and 'region_slot_quality' in axis_out:
                slot_rel_terms.append(axis_out['region_slot_quality'].reshape(-1).detach().clamp(0, 1))
            if slot_rel_terms:
                if slot_rel_source == 'max' and len(slot_rel_terms) > 1:
                    slot_reliability = torch.stack(slot_rel_terms, dim=0).max(dim=0).values
                else:
                    slot_reliability = torch.stack(slot_rel_terms, dim=0).mean(dim=0)
                slot_reliability = slot_reliability.clamp(
                    min=min(max(self.axis_slot_reliability_min, 0.0), 1.0),
                    max=1.0).to(dtype=axis_quality.dtype, device=axis_quality.device)
                if slot_reliability.numel() == axis_quality.numel():
                    axis_quality = (
                        (1.0 - slot_rel_blend) * axis_quality +
                        slot_rel_blend * slot_reliability).clamp(
                            min=self.axis_inference_quality_min,
                            max=self.axis_inference_quality_max)
        angle_for_refine = angles
        axis_u = torch.stack([torch.cos(angle_for_refine), torch.sin(angle_for_refine)], dim=-1)
        axis_v = torch.stack([-torch.sin(angle_for_refine), torch.cos(angle_for_refine)], dim=-1)
        norm_major = wh.max(dim=-1).values.clamp(min=1.0)
        norm_minor = wh.min(dim=-1).values.clamp(min=1.0)
        center_delta = axis_out['center_delta']
        log_wh_delta = axis_out['log_wh_delta']
        refined_centers = centers + (
            center_delta[:, :1] * norm_major[:, None] * axis_u +
            center_delta[:, 1:] * norm_minor[:, None] * axis_v)
        refined_wh = wh * log_wh_delta.exp()
        if self.use_axis_boundary_refine and 'boundary_log_minor_delta' in axis_out:
            minor_is_h = wh[:, 1] <= wh[:, 0]
            minor_scale = axis_out['boundary_log_minor_delta'].exp().clamp(min=0.2, max=5.0)
            refined_wh = refined_wh.clone()
            refined_wh[:, 1] = torch.where(minor_is_h, refined_wh[:, 1] * minor_scale, refined_wh[:, 1])
            refined_wh[:, 0] = torch.where(~minor_is_h, refined_wh[:, 0] * minor_scale, refined_wh[:, 0])
        refined_angles = axis_out['axis_angle']
        refined_rboxes = torch.cat([refined_centers, refined_wh, refined_angles[:, None]], dim=-1)
        if self.axis_inference_fusion_mode == 'quality_soft':
            lam = axis_quality.pow(self.axis_inference_quality_power).clamp(
                min=self.axis_quality_fusion_min, max=self.axis_quality_fusion_max)
            final_centers = centers + lam[:, None] * (refined_centers - centers)
            final_log_wh = lam[:, None] * torch.log(refined_wh / wh.clamp(min=1.0)).clamp(
                min=-self.axis_token_transformer.max_log_wh_delta,
                max=self.axis_token_transformer.max_log_wh_delta)
            final_wh = wh * final_log_wh.exp()
            d_angle = wrap_pi_half(refined_angles - base_rboxes[:, 4])
            final_angles = wrap_pi_half(base_rboxes[:, 4] + lam * d_angle)
            final_rboxes = torch.cat([final_centers, final_wh, final_angles[:, None]], dim=-1)
        elif self.axis_inference_fusion_mode == 'residual_limited':
            lam = axis_quality.pow(self.axis_inference_quality_power).clamp(min=0.0, max=1.0)
            lam = lam * self.axis_residual_lambda_max
            final_centers = centers + lam[:, None] * (refined_centers - centers)
            final_log_wh = lam[:, None] * torch.log(refined_wh / wh.clamp(min=1.0)).clamp(
                min=-self.axis_token_transformer.max_log_wh_delta,
                max=self.axis_token_transformer.max_log_wh_delta)
            final_wh = wh * final_log_wh.exp()
            d_angle = wrap_pi_half(refined_angles - base_rboxes[:, 4])
            final_angles = wrap_pi_half(base_rboxes[:, 4] + lam * d_angle)
            final_rboxes = torch.cat([final_centers, final_wh, final_angles[:, None]], dim=-1)
        elif self.axis_inference_fusion_mode == 'score_guarded_residual':
            lam = axis_quality.pow(self.axis_inference_quality_power).clamp(min=0.0, max=1.0)
            lam = lam * self.axis_residual_lambda_max
            if score_prior is not None and score_prior.numel() == lam.numel():
                low = self.axis_inference_score_guard_low
                high = max(self.axis_inference_score_guard_high, low + 1e-6)
                guard = ((high - score_prior.detach()) / (high - low)).clamp(0.0, 1.0)
                guard = guard.pow(max(self.axis_inference_score_guard_power, 1e-6))
                guard = guard.clamp(min=self.axis_inference_score_guard_min, max=1.0)
                lam = lam * guard
            final_centers = centers + lam[:, None] * (refined_centers - centers)
            final_log_wh = lam[:, None] * torch.log(refined_wh / wh.clamp(min=1.0)).clamp(
                min=-self.axis_token_transformer.max_log_wh_delta,
                max=self.axis_token_transformer.max_log_wh_delta)
            final_wh = wh * final_log_wh.exp()
            d_angle = wrap_pi_half(refined_angles - base_rboxes[:, 4])
            final_angles = wrap_pi_half(base_rboxes[:, 4] + lam * d_angle)
            final_rboxes = torch.cat([final_centers, final_wh, final_angles[:, None]], dim=-1)
        elif self.axis_inference_fusion_mode == 'sat_direct':
            lam = axis_quality.new_ones(axis_quality.shape)
            final_rboxes = refined_rboxes
        else:
            lam = axis_quality.new_zeros(axis_quality.shape)
            final_rboxes = base_rboxes
        if return_axis_out:
            return final_rboxes, axis_quality, lam, axis_out
        return final_rboxes, axis_quality, lam

    def nested_projection(self, pred, target):
        target_xy1 = target[..., 0:2] - target[..., 2:4] / 2
        target_xy2 = target[..., 0:2] + target[..., 2:4] / 2
        target_projected = torch.cat((target_xy1, target_xy2), -1)
        pred_xy = pred[..., 0:2]
        pred_wh = pred[..., 2:4]
        da = pred[..., 4] - target[..., 4]
        cosa = torch.cos(da).abs()
        sina = torch.sin(da).abs()
        pred_wh = torch.matmul(
            torch.stack((cosa, sina, sina, cosa), -1).view(*cosa.shape, 2, 2),
            pred_wh[..., None])[..., 0]
        pred_xy1 = pred_xy - pred_wh / 2
        pred_xy2 = pred_xy + pred_wh / 2
        pred_projected = torch.cat((pred_xy1, pred_xy2), -1)
        return pred_projected, target_projected

    def _get_rotation_agnostic_mask(self, cls):
        _rot_agnostic_mask = torch.zeros_like(cls, dtype=torch.bool)
        for c in self.rotation_agnostic_classes:
            _rot_agnostic_mask = torch.logical_or(_rot_agnostic_mask, cls == c)
        return _rot_agnostic_mask

    def loss_by_feat(
        self,
        cls_scores: List[Tensor],
        bbox_preds: List[Tensor],
        angle_preds: List[Tensor],
        centernesses: List[Tensor],
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        """Calculate the loss based on the features extracted by the detection
        head.

        Args:
            cls_scores (list[Tensor]): Box scores for each scale level in
                weakly supervised barch, each is a 4D-tensor, the channel
                number is num_points * num_classes.
            bbox_preds (list[Tensor]): Box energies / deltas for each scale
                level in weakly supervised barch, each is a 4D-tensor, the
                channel number is num_points * 4.
            angle_preds (list[Tensor]): Box angle for each scale level in
                weakly supervised barch, each is a 4D-tensor, the channel
                number is num_points * encode_size.
            centernesses (list[Tensor]): centerness for each scale level in
                weakly supervised barch, each is a 4D-tensor, the channel
                number is num_points * 1.
            bbox_preds_ss (list[Tensor]): Box energies / deltas for each scale
                level in self-supervised barch, each is a 4D-tensor, the
                channel number is num_points * 4.
            angle_preds_ss (list[Tensor]): Box angle for each scale level in
                self-supervised barch, each is a 4D-tensor, the channel number
                is num_points * encode_size.
            rot (float): Angle of view rotation.
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance.  It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], Optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        assert len(cls_scores) == len(bbox_preds) \
               == len(angle_preds) == len(centernesses)

        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        all_level_points = self.prior_generator.grid_priors(
            featmap_sizes,
            dtype=bbox_preds[0].dtype,
            device=bbox_preds[0].device)
        # bbox_targets here is in format t,b,l,r
        # angle_targets is not coded here
        labels, bbox_targets, angle_targets, ar_angle_targets, ar_quality_targets, \
            ar_aux_angle_targets, ar_aux_quality_targets, bid_targets = self.get_targets(
            all_level_points, batch_gt_instances)

        num_imgs = cls_scores[0].size(0)
        # flatten cls_scores, bbox_preds, angle_preds and centerness
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(-1, self.cls_out_channels)
            for cls_score in cls_scores
        ]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(-1, 4)
            for bbox_pred in bbox_preds
        ]
        flatten_angle_preds = [
            angle_pred.permute(0, 2, 3,
                               1).reshape(-1, self.angle_coder.encode_size)
            for angle_pred in angle_preds
        ]
        flatten_centerness = [
            centerness.permute(0, 2, 3, 1).reshape(-1)
            for centerness in centernesses
        ]
        flatten_geometry_quality = None
        if self.use_geometry_quality_head and self._cached_geometry_quality_preds is not None:
            flatten_geometry_quality = [
                quality.permute(0, 2, 3, 1).reshape(-1)
                for quality in self._cached_geometry_quality_preds
            ]
            flatten_geometry_quality = torch.cat(flatten_geometry_quality)
        flatten_r8_objectness = None
        if self.use_r8_detached_objectness and self._cached_r8_objectness_preds is not None:
            flatten_r8_objectness = [
                obj.permute(0, 2, 3, 1).reshape(-1)
                for obj in self._cached_r8_objectness_preds
            ]
            flatten_r8_objectness = torch.cat(flatten_r8_objectness)
        flatten_axis_recall_objectness = None
        if self.use_axis_recall_objectness and self._cached_axis_recall_objectness_preds is not None:
            flatten_axis_recall_objectness = [
                obj.permute(0, 2, 3, 1).reshape(-1)
                for obj in self._cached_axis_recall_objectness_preds
            ]
            flatten_axis_recall_objectness = torch.cat(flatten_axis_recall_objectness)
        flatten_axis_candidate_quality = None
        if self.use_axis_candidate_quality and self._cached_axis_candidate_quality_preds is not None:
            flatten_axis_candidate_quality = [
                quality.permute(0, 2, 3, 1).reshape(-1)
                for quality in self._cached_axis_candidate_quality_preds
            ]
            flatten_axis_candidate_quality = torch.cat(flatten_axis_candidate_quality)
        flatten_pure_slot_ctr_logit = None
        flatten_pure_slot_cls_logit = None
        if getattr(self, '_pure_slot_cls_logit_deltas', None):
            flatten_pure_slot_cls_logit = []
            for delta in self._pure_slot_cls_logit_deltas:
                delta = delta.permute(0, 2, 3, 1)
                if delta.size(-1) == self.num_classes:
                    flatten_pure_slot_cls_logit.append(
                        delta.reshape(-1, self.num_classes))
                else:
                    flatten_pure_slot_cls_logit.append(delta.reshape(-1))
            flatten_pure_slot_cls_logit = torch.cat(flatten_pure_slot_cls_logit)
        if getattr(self, '_pure_slot_ctr_logit_deltas', None):
            flatten_pure_slot_ctr_logit = [
                delta.permute(0, 2, 3, 1).reshape(-1)
                for delta in self._pure_slot_ctr_logit_deltas
            ]
            flatten_pure_slot_ctr_logit = torch.cat(flatten_pure_slot_ctr_logit)
        flatten_cls_scores = torch.cat(flatten_cls_scores)
        flatten_bbox_preds = torch.cat(flatten_bbox_preds)
        flatten_angle_preds = torch.cat(flatten_angle_preds)
        flatten_centerness = torch.cat(flatten_centerness)
        flatten_labels = torch.cat(labels)
        flatten_bbox_targets = torch.cat(bbox_targets)
        flatten_angle_targets = torch.cat(angle_targets)
        flatten_ar_angle_targets = torch.cat(ar_angle_targets)
        flatten_ar_quality_targets = torch.cat(ar_quality_targets)
        flatten_ar_aux_angle_targets = torch.cat(ar_aux_angle_targets)
        flatten_ar_aux_quality_targets = torch.cat(ar_aux_quality_targets)
        flatten_bid_targets = torch.cat(bid_targets)
        # repeat points to align with bbox_preds
        flatten_points = torch.cat(
            [points.repeat(num_imgs, 1) for points in all_level_points])
        flatten_level_ids = torch.cat([
            torch.full((points.size(0) * num_imgs,), i, device=bbox_preds[0].device, dtype=torch.long)
            for i, points in enumerate(all_level_points)
        ])
        flatten_img_ids = torch.cat([
            torch.arange(num_imgs, device=bbox_preds[0].device, dtype=torch.long).repeat_interleave(points.size(0))
            for points in all_level_points
        ])

        # FG cat_id: [0, num_classes -1], BG cat_id: num_classes
        bg_class_ind = self.num_classes
        pos_inds = ((flatten_labels >= 0) &
                    (flatten_labels < bg_class_ind)).nonzero().reshape(-1)
        num_pos = torch.tensor(
            len(pos_inds), dtype=torch.float, device=bbox_preds[0].device)
        num_pos = max(reduce_mean(num_pos), 1.0)
        pos_bbox_preds = flatten_bbox_preds[pos_inds]
        pos_angle_preds = flatten_angle_preds[pos_inds]
        pos_centerness = flatten_centerness[pos_inds]
        pos_pure_slot_cls_logit = None
        if flatten_pure_slot_cls_logit is not None:
            pos_pure_slot_cls_logit = flatten_pure_slot_cls_logit[pos_inds]
        pos_pure_slot_ctr_logit = None
        if flatten_pure_slot_ctr_logit is not None:
            pos_pure_slot_ctr_logit = flatten_pure_slot_ctr_logit[pos_inds]
        pos_geometry_quality = None
        if flatten_geometry_quality is not None:
            pos_geometry_quality = flatten_geometry_quality[pos_inds]
        pos_bbox_targets = flatten_bbox_targets[pos_inds]
        pos_angle_targets = flatten_angle_targets[pos_inds]
        pos_ar_angle_targets = flatten_ar_angle_targets[pos_inds]
        pos_ar_quality_targets = flatten_ar_quality_targets[pos_inds]
        pos_ar_aux_angle_targets = flatten_ar_aux_angle_targets[pos_inds]
        pos_ar_aux_quality_targets = flatten_ar_aux_quality_targets[pos_inds]
        pos_bid_targets = flatten_bid_targets[pos_inds]
        pos_centerness_targets = self.centerness_target(pos_bbox_targets)
        cls_loss_weight = None
        loss_sat_cls_quality_weight = flatten_bbox_preds.sum() * 0
        loss_sat_cls_quality_target = flatten_bbox_preds.sum() * 0
        loss_r8_objectness = flatten_bbox_preds.sum() * 0
        loss_r8_objectness_pos = flatten_bbox_preds.sum() * 0
        loss_r8_objectness_neg = flatten_bbox_preds.sum() * 0
        loss_r8_objectness_gap = flatten_bbox_preds.sum() * 0
        loss_r8_objectness_target = flatten_bbox_preds.sum() * 0
        loss_axis_recall_objectness = flatten_bbox_preds.sum() * 0
        loss_axis_recall_objectness_pos = flatten_bbox_preds.sum() * 0
        loss_axis_recall_objectness_neg = flatten_bbox_preds.sum() * 0
        loss_axis_recall_objectness_gap = flatten_bbox_preds.sum() * 0
        loss_axis_recall_objectness_target = flatten_bbox_preds.sum() * 0
        loss_axis_candidate_quality = flatten_bbox_preds.sum() * 0
        loss_axis_candidate_rank = flatten_bbox_preds.sum() * 0
        loss_axis_candidate_quality_pred = flatten_bbox_preds.sum() * 0
        loss_axis_candidate_quality_target = flatten_bbox_preds.sum() * 0
        loss_axis_candidate_quality_corr = flatten_bbox_preds.sum() * 0
        loss_axis_candidate_quality_pair_frac = flatten_bbox_preds.sum() * 0
        loss_axis_slotsat_recall = flatten_bbox_preds.sum() * 0
        loss_axis_slotsat_recall_pred = flatten_bbox_preds.sum() * 0
        loss_axis_slotsat_recall_target = flatten_bbox_preds.sum() * 0
        loss_axis_slotsat_recall_corr = flatten_bbox_preds.sum() * 0
        if self.use_geometry_aware_cls_weight:
            cls_loss_weight = flatten_cls_scores.new_ones(flatten_labels.shape)
            if len(pos_inds) > 0:
                pos_cls_quality = pos_ar_quality_targets.detach().float().clamp(0.0, 1.0)
                if pos_cls_quality.dim() > 1:
                    pos_cls_quality = pos_cls_quality.mean(dim=-1)
                pos_cls_quality = pos_cls_quality.reshape(-1)
                if self.geometry_cls_use_centerness:
                    pos_center_quality = pos_centerness_targets.detach().clamp(0.0, 1.0).reshape(-1)
                    pos_cls_quality = torch.sqrt(
                        (pos_cls_quality * pos_center_quality).clamp(min=1e-6))
                if self.geometry_cls_quality_power != 1.0:
                    pos_cls_quality = pos_cls_quality.pow(self.geometry_cls_quality_power)
                cls_factor = (
                    1.0 - self.geometry_cls_quality_lambda +
                    self.geometry_cls_quality_lambda * pos_cls_quality)
                cls_factor = cls_factor.clamp(
                    min=self.geometry_cls_quality_min, max=1.0).reshape(-1)
                cls_loss_weight[pos_inds] = cls_factor
                loss_sat_cls_quality_weight = cls_factor.mean().detach()
                loss_sat_cls_quality_target = pos_cls_quality.mean().detach()
        loss_cls = self.loss_cls(
            flatten_cls_scores, flatten_labels, weight=cls_loss_weight,
            avg_factor=num_pos)
        if (self.use_r8_detached_objectness and self.r8_objectness_loss_weight > 0 and
                flatten_r8_objectness is not None):
            obj_target = flatten_r8_objectness.new_zeros(flatten_r8_objectness.shape)
            if len(pos_inds) > 0:
                if self.r8_objectness_use_centerness_target:
                    pos_obj_target = pos_centerness_targets.detach().clamp(0.0, 1.0).reshape(-1)
                else:
                    pos_obj_target = torch.ones_like(pos_centerness_targets.detach().reshape(-1))
                obj_target[pos_inds] = pos_obj_target
                loss_r8_objectness_target = pos_obj_target.mean().detach()
            obj_prob = flatten_r8_objectness.sigmoid()
            obj_bce = F.binary_cross_entropy_with_logits(
                flatten_r8_objectness, obj_target, reduction='none')
            obj_pt = obj_prob * obj_target + (1.0 - obj_prob) * (1.0 - obj_target)
            obj_alpha = (self.r8_objectness_focal_alpha * obj_target +
                         (1.0 - self.r8_objectness_focal_alpha) * (1.0 - obj_target))
            obj_weight = obj_alpha * (1.0 - obj_pt).clamp(min=0).pow(
                self.r8_objectness_focal_gamma)
            loss_r8_objectness = self.r8_objectness_loss_weight * (
                obj_bce * obj_weight).sum() / obj_weight.sum().detach().clamp(min=1.0)
            if len(pos_inds) > 0:
                pos_prob = obj_prob[pos_inds]
                loss_r8_objectness_pos = pos_prob.mean().detach()
            neg_inds = (flatten_labels == bg_class_ind).nonzero().reshape(-1)
            if len(neg_inds) > 0:
                neg_prob = obj_prob[neg_inds]
                loss_r8_objectness_neg = neg_prob.mean().detach()
            loss_r8_objectness_gap = (
                loss_r8_objectness_pos - loss_r8_objectness_neg).detach()
        if (self.use_axis_recall_objectness and self.axis_recall_objectness_loss_weight > 0 and
                flatten_axis_recall_objectness is not None):
            recall_target = flatten_axis_recall_objectness.new_zeros(
                flatten_axis_recall_objectness.shape)
            if len(pos_inds) > 0:
                if self.axis_recall_objectness_use_centerness_target:
                    pos_recall_target = pos_centerness_targets.detach().clamp(0.0, 1.0).reshape(-1)
                else:
                    pos_recall_target = torch.ones_like(pos_centerness_targets.detach().reshape(-1))
                recall_target[pos_inds] = pos_recall_target
                loss_axis_recall_objectness_target = pos_recall_target.mean().detach()
            recall_prob = flatten_axis_recall_objectness.sigmoid()
            recall_bce = F.binary_cross_entropy_with_logits(
                flatten_axis_recall_objectness, recall_target, reduction='none')
            recall_pt = recall_prob * recall_target + (1.0 - recall_prob) * (1.0 - recall_target)
            recall_alpha = (self.axis_recall_objectness_focal_alpha * recall_target +
                            (1.0 - self.axis_recall_objectness_focal_alpha) *
                            (1.0 - recall_target))
            recall_weight = recall_alpha * (1.0 - recall_pt).clamp(min=0).pow(
                self.axis_recall_objectness_focal_gamma)
            loss_axis_recall_objectness = self.axis_recall_objectness_loss_weight * (
                recall_bce * recall_weight).sum() / recall_weight.sum().detach().clamp(min=1.0)
            if len(pos_inds) > 0:
                loss_axis_recall_objectness_pos = recall_prob[pos_inds].mean().detach()
            neg_inds = (flatten_labels == bg_class_ind).nonzero().reshape(-1)
            if len(neg_inds) > 0:
                loss_axis_recall_objectness_neg = recall_prob[neg_inds].mean().detach()
            loss_axis_recall_objectness_gap = (
                loss_axis_recall_objectness_pos - loss_axis_recall_objectness_neg).detach()
        pos_geometry_supervision_weight = None
        loss_sat_geo_pos_weight = flatten_bbox_preds.sum() * 0
        loss_sat_geo_pos_target = flatten_bbox_preds.sum() * 0
        if self.use_geometry_positive_reweight and len(pos_inds) > 0:
            pos_geo_quality = pos_ar_quality_targets.detach().float().clamp(0.0, 1.0)
            if pos_geo_quality.dim() > 1:
                pos_geo_quality = pos_geo_quality.mean(dim=-1)
            pos_geo_quality = pos_geo_quality.reshape(-1)
            if self.geometry_pos_weight_power != 1.0:
                pos_geo_quality = pos_geo_quality.pow(self.geometry_pos_weight_power)
            pos_geometry_supervision_weight = (
                self.geometry_pos_weight_min +
                (1.0 - self.geometry_pos_weight_min) * pos_geo_quality).clamp(
                    min=self.geometry_pos_weight_min, max=1.0).reshape(-1)
            loss_sat_geo_pos_weight = pos_geometry_supervision_weight.mean().detach()
            loss_sat_geo_pos_target = pos_geo_quality.mean().detach()
        # centerness weighted iou loss
        centerness_denorm = max(
            reduce_mean(pos_centerness_targets.sum().detach()), 1e-6)

        loss_sat_vote_std = flatten_bbox_preds.sum() * 0
        loss_sat_effective_votes = flatten_bbox_preds.sum() * 0
        loss_sat_token_oob = flatten_bbox_preds.sum() * 0
        loss_sat_weight_entropy = flatten_bbox_preds.sum() * 0
        loss_sat_active_segments = flatten_bbox_preds.sum() * 0
        loss_sat_active_ratio = flatten_bbox_preds.sum() * 0
        loss_sat_reliability = flatten_bbox_preds.sum() * 0
        loss_sat_reliable_ratio = flatten_bbox_preds.sum() * 0
        loss_sat_teacher_w = flatten_bbox_preds.sum() * 0
        loss_sat_vote_w = flatten_bbox_preds.sum() * 0
        loss_sat_axis_quality = flatten_bbox_preds.sum() * 0
        loss_sat_quality_target = flatten_bbox_preds.sum() * 0
        loss_sat_refine_center = flatten_bbox_preds.sum() * 0
        loss_sat_refine_wh = flatten_bbox_preds.sum() * 0
        loss_sat_gate_mean = flatten_bbox_preds.sum() * 0
        loss_sat_gate_entropy = flatten_bbox_preds.sum() * 0
        loss_sat_geometry_quality = flatten_bbox_preds.sum() * 0
        loss_sat_uncertainty_weight = flatten_bbox_preds.sum() * 0
        loss_sat_boundary = flatten_bbox_preds.sum() * 0
        loss_sat_boundary_center = flatten_bbox_preds.sum() * 0
        loss_sat_boundary_minor = flatten_bbox_preds.sum() * 0
        loss_sat_boundary_disagreement = flatten_bbox_preds.sum() * 0
        loss_sat_segment_top1 = flatten_bbox_preds.sum() * 0
        loss_sat_refine_lambda = flatten_bbox_preds.sum() * 0
        loss_sat_base_iou_protect = flatten_bbox_preds.sum() * 0
        loss_sat_base_iou = flatten_bbox_preds.sum() * 0
        loss_sat_refined_iou = flatten_bbox_preds.sum() * 0
        loss_sat_delta_iou = flatten_bbox_preds.sum() * 0
        loss_sat_refine_improve = flatten_bbox_preds.sum() * 0
        loss_sat_refine_hurt = flatten_bbox_preds.sum() * 0
        loss_sat_head_distill = flatten_bbox_preds.sum() * 0
        loss_sat_head_distill_weight = flatten_bbox_preds.sum() * 0
        loss_sat_residual_consistency = flatten_bbox_preds.sum() * 0
        loss_sat_k1_segment_consistency = flatten_bbox_preds.sum() * 0
        loss_sat_k1_boundary_consistency = flatten_bbox_preds.sum() * 0
        loss_sat_k1_quality_consistency = flatten_bbox_preds.sum() * 0
        loss_sat_k2_ws_condition = flatten_bbox_preds.sum() * 0
        loss_sat_k2_center = flatten_bbox_preds.sum() * 0
        loss_sat_k2_wh = flatten_bbox_preds.sum() * 0
        loss_sat_k2_angle = flatten_bbox_preds.sum() * 0
        loss_sat_k2_weight = flatten_bbox_preds.sum() * 0
        loss_sat_k3_short_axis = flatten_bbox_preds.sum() * 0
        loss_sat_k3_minor_center = flatten_bbox_preds.sum() * 0
        loss_sat_k3_minor_wh = flatten_bbox_preds.sum() * 0
        loss_sat_k3_weight = flatten_bbox_preds.sum() * 0
        loss_sat_k5_boundary_quality = flatten_bbox_preds.sum() * 0
        loss_sat_k5_boundary_uncertainty = flatten_bbox_preds.sum() * 0
        loss_sat_k6_geom_weight = flatten_bbox_preds.sum() * 0
        loss_sat_k7_decoupled = flatten_bbox_preds.sum() * 0
        loss_sat_k7_major = flatten_bbox_preds.sum() * 0
        loss_sat_k7_minor = flatten_bbox_preds.sum() * 0
        loss_sat_slot_fg = flatten_bbox_preds.sum() * 0
        loss_sat_slot_bd = flatten_bbox_preds.sum() * 0
        loss_sat_slot_bg = flatten_bbox_preds.sum() * 0
        loss_sat_slot_entropy = flatten_bbox_preds.sum() * 0
        loss_sat_slot_bg_dominance = flatten_bbox_preds.sum() * 0
        loss_sat_slot_residual_norm = flatten_bbox_preds.sum() * 0
        loss_object_slot_fg = flatten_bbox_preds.sum() * 0
        loss_object_slot_bd = flatten_bbox_preds.sum() * 0
        loss_object_slot_bg = flatten_bbox_preds.sum() * 0
        loss_object_slot_entropy = flatten_bbox_preds.sum() * 0
        loss_object_slot_fg_bg_contrast = flatten_bbox_preds.sum() * 0
        loss_object_slot_boundary_contrast = flatten_bbox_preds.sum() * 0
        loss_object_slot_boundary_peakiness = flatten_bbox_preds.sum() * 0
        loss_object_slot_axis_alignment = flatten_bbox_preds.sum() * 0
        loss_object_slot_token_shift = flatten_bbox_preds.sum() * 0
        loss_object_slot_quality = flatten_bbox_preds.sum() * 0
        loss_object_slot_fg_purity = flatten_bbox_preds.sum() * 0
        loss_object_slot_bd_reliability = flatten_bbox_preds.sum() * 0
        loss_object_slot_prior_adapt = flatten_bbox_preds.sum() * 0
        loss_object_slot_purify_gate = flatten_bbox_preds.sum() * 0
        loss_object_slot_purify_delta = flatten_bbox_preds.sum() * 0
        loss_object_slot_center_fg = flatten_bbox_preds.sum() * 0
        loss_object_slot_boundary_bd = flatten_bbox_preds.sum() * 0
        loss_object_slot_endpoint_bg = flatten_bbox_preds.sum() * 0
        loss_object_slot_fg_boundary_gap = flatten_bbox_preds.sum() * 0
        loss_object_slot_bd_axis_gap = flatten_bbox_preds.sum() * 0
        loss_object_slot_adaptive_gate = flatten_bbox_preds.sum() * 0
        loss_object_slot_adaptive_delta = flatten_bbox_preds.sum() * 0
        loss_region_slot_fg = flatten_bbox_preds.sum() * 0
        loss_region_slot_bd = flatten_bbox_preds.sum() * 0
        loss_region_slot_bg = flatten_bbox_preds.sum() * 0
        loss_region_slot_entropy = flatten_bbox_preds.sum() * 0
        loss_region_slot_fg_bg_contrast = flatten_bbox_preds.sum() * 0
        loss_region_slot_bd_bg_contrast = flatten_bbox_preds.sum() * 0
        loss_region_slot_center_fg = flatten_bbox_preds.sum() * 0
        loss_region_slot_boundary_bd = flatten_bbox_preds.sum() * 0
        loss_region_slot_outer_bg = flatten_bbox_preds.sum() * 0
        loss_region_slot_fg_inner_gap = flatten_bbox_preds.sum() * 0
        loss_region_slot_bg_outer_gap = flatten_bbox_preds.sum() * 0
        loss_region_slot_bd_ring_gap = flatten_bbox_preds.sum() * 0
        loss_region_slot_role_separation = flatten_bbox_preds.sum() * 0
        loss_region_slot_confidence = flatten_bbox_preds.sum() * 0
        loss_region_slot_prior_adapt = flatten_bbox_preds.sum() * 0
        loss_region_slot_token_shift = flatten_bbox_preds.sum() * 0
        loss_region_slot_quality = flatten_bbox_preds.sum() * 0
        loss_region_slot_fg_purity = flatten_bbox_preds.sum() * 0
        loss_region_slot_bd_reliability = flatten_bbox_preds.sum() * 0
        loss_region_slot_oob = flatten_bbox_preds.sum() * 0
        loss_region_slot_token_shift = flatten_bbox_preds.sum() * 0
        loss_region_slot_raw_token_shift = flatten_bbox_preds.sum() * 0
        loss_region_slot_role_loss_log = flatten_bbox_preds.sum() * 0
        loss_region_slot_bidirectional_delta = flatten_bbox_preds.sum() * 0
        loss_region_slot_boundary_delta = flatten_bbox_preds.sum() * 0
        loss_region_slot_route_fg = flatten_bbox_preds.sum() * 0
        loss_region_slot_route_bd = flatten_bbox_preds.sum() * 0
        loss_region_slot_route_bg = flatten_bbox_preds.sum() * 0
        loss_region_slot_route_gate = flatten_bbox_preds.sum() * 0
        loss_region_slot_route_objectness = flatten_bbox_preds.sum() * 0
        loss_region_slot_route_delta = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_gate = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_min = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_max = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_entropy = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_fg = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_bd = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_bg = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_residual_abs = flatten_bbox_preds.sum() * 0
        loss_region_slot_segment_assignment = flatten_bbox_preds.sum() * 0
        loss_region_slot_segment_assignment_min = flatten_bbox_preds.sum() * 0
        loss_region_slot_segment_assignment_max = flatten_bbox_preds.sum() * 0
        loss_region_slot_assignment_logit_bias_abs = flatten_bbox_preds.sum() * 0
        loss_token_router_axis = flatten_bbox_preds.sum() * 0
        loss_token_router_boundary = flatten_bbox_preds.sum() * 0
        loss_token_router_context = flatten_bbox_preds.sum() * 0
        loss_boundary_contrast_delta = flatten_bbox_preds.sum() * 0
        loss_reliability_gate_mean = flatten_bbox_preds.sum() * 0
        loss_reliability_gate_min = flatten_bbox_preds.sum() * 0
        loss_reliability_gate_max = flatten_bbox_preds.sum() * 0
        loss_reliability_gate_raw = flatten_bbox_preds.sum() * 0
        loss_reliability_gate_entropy = flatten_bbox_preds.sum() * 0
        loss_object_quality_target = flatten_bbox_preds.sum() * 0
        loss_fg_purity_target = flatten_bbox_preds.sum() * 0
        loss_bd_reliability_target = flatten_bbox_preds.sum() * 0
        loss_axis_object_quality = flatten_bbox_preds.sum() * 0
        loss_axis_fg_purity = flatten_bbox_preds.sum() * 0
        loss_axis_bd_reliability = flatten_bbox_preds.sum() * 0
        loss_region_slot_role = flatten_bbox_preds.sum() * 0
        loss_region_slot_quality = flatten_bbox_preds.sum() * 0
        loss_region_slot_quality_target = flatten_bbox_preds.sum() * 0
        loss_m2_z_mean = flatten_bbox_preds.sum() * 0
        loss_m2_z_std = flatten_bbox_preds.sum() * 0
        loss_m2_delta_mean = flatten_bbox_preds.sum() * 0
        loss_m2_delta_std = flatten_bbox_preds.sum() * 0
        loss_m2_delta_l2 = flatten_bbox_preds.sum() * 0
        loss_m2_gamma = flatten_bbox_preds.sum() * 0
        loss_m2_delta_ratio = flatten_bbox_preds.sum() * 0
        loss_m2_grid_oob = flatten_bbox_preds.sum() * 0
        loss_m2_boundary_entropy = flatten_bbox_preds.sum() * 0
        loss_m2_boundary_width = flatten_bbox_preds.sum() * 0
        loss_m2_boundary_oob = flatten_bbox_preds.sum() * 0
        loss_m2_weak_boundary_kl = flatten_bbox_preds.sum() * 0
        loss_m2_weak_boundary_peak = flatten_bbox_preds.sum() * 0
        loss_m2_weak_boundary = flatten_bbox_preds.sum() * 0
        loss_pure_slot_fg = flatten_bbox_preds.sum() * 0
        loss_pure_slot_bd = flatten_bbox_preds.sum() * 0
        loss_pure_slot_bg = flatten_bbox_preds.sum() * 0
        loss_pure_slot_entropy = flatten_bbox_preds.sum() * 0
        loss_pure_slot_gate = flatten_bbox_preds.sum() * 0
        loss_pure_slot_aspect_gate = flatten_bbox_preds.sum() * 0
        loss_pure_slot_factor = flatten_bbox_preds.sum() * 0
        loss_pure_slot_delta = flatten_bbox_preds.sum() * 0
        loss_pure_slot_role_cls_delta = flatten_bbox_preds.sum() * 0
        loss_pure_slot_role_ctr_delta = flatten_bbox_preds.sum() * 0
        loss_pure_slot_role_cls_logit_delta = flatten_bbox_preds.sum() * 0
        loss_pure_slot_role_ctr_logit_delta = flatten_bbox_preds.sum() * 0
        loss_pure_slot_prior = flatten_bbox_preds.sum() * 0
        loss_pure_slot_fg_bg_contrast = flatten_bbox_preds.sum() * 0
        loss_pure_slot_bd_bg_contrast = flatten_bbox_preds.sum() * 0
        loss_pure_slot_cls_aux = flatten_bbox_preds.sum() * 0
        loss_pure_slot_cls_aux_pos = flatten_bbox_preds.sum() * 0
        loss_pure_slot_cls_aux_neg = flatten_bbox_preds.sum() * 0
        loss_pure_slot_cls_aux_gap = flatten_bbox_preds.sum() * 0
        loss_pure_slot_ctr_aux = flatten_bbox_preds.sum() * 0
        loss_pure_slot_ctr_aux_pos = flatten_bbox_preds.sum() * 0
        loss_pure_slot_ctr_aux_neg = flatten_bbox_preds.sum() * 0
        loss_pure_slot_ctr_aux_gap = flatten_bbox_preds.sum() * 0
        loss_pure_slot_ctr_aux_target = flatten_bbox_preds.sum() * 0
        loss_pure_slot_aux = flatten_bbox_preds.sum() * 0
        loss_pure_slot_role_balance = flatten_bbox_preds.sum() * 0
        probe_ar_factor = flatten_bbox_preds.new_tensor(
            self._ar_residual_factor()).detach()
        probe_axis_factor = flatten_bbox_preds.new_tensor(
            self._axis_residual_factor()).detach()
        probe_axis_adapter_factor = flatten_bbox_preds.new_tensor(
            self._axis_geometry_adapter_factor()).detach()
        probe_pure_slot_factor = flatten_bbox_preds.new_tensor(
            self._pure_slot_adapter_factor()).detach()
        if hasattr(num_pos, 'detach'):
            probe_num_pos = num_pos.detach()
        else:
            probe_num_pos = flatten_bbox_preds.new_tensor(float(num_pos))
        probe_num_axis_samples = flatten_bbox_preds.sum() * 0
        probe_geom_rel_min = flatten_bbox_preds.sum() * 0
        probe_geom_rel_max = flatten_bbox_preds.sum() * 0
        probe_active_seg_min = flatten_bbox_preds.sum() * 0
        probe_active_seg_max = flatten_bbox_preds.sum() * 0
        probe_axis_quality_gt_05 = flatten_bbox_preds.sum() * 0
        probe_quality_target_gt_005 = flatten_bbox_preds.sum() * 0
        probe_refined_iou_valid = flatten_bbox_preds.sum() * 0
        probe_refine_improve_minus_hurt = flatten_bbox_preds.sum() * 0
        probe_object_quality_blend = flatten_bbox_preds.new_tensor(
            self.axis_object_quality_target_blend).detach()
        probe_region_quality_blend = flatten_bbox_preds.new_tensor(
            self.axis_region_slot_quality_score_blend).detach()
        probe_base_geom_rel_mean = flatten_bbox_preds.sum() * 0
        probe_slot_rel_mean = flatten_bbox_preds.sum() * 0
        probe_slot_rel_blend = flatten_bbox_preds.new_tensor(
            self.axis_slot_reliability_blend).detach()
        if getattr(self, '_pure_slot_stats', None):
            def _avg_pure_slot_stat(key):
                vals = [
                    s[key].to(device=flatten_bbox_preds.device)
                    for s in self._pure_slot_stats
                ]
                return torch.stack([v.reshape(()) for v in vals]).mean()
            loss_pure_slot_fg = _avg_pure_slot_stat('fg')
            loss_pure_slot_bd = _avg_pure_slot_stat('bd')
            loss_pure_slot_bg = _avg_pure_slot_stat('bg')
            loss_pure_slot_entropy = _avg_pure_slot_stat('entropy')
            loss_pure_slot_gate = _avg_pure_slot_stat('gate')
            loss_pure_slot_aspect_gate = _avg_pure_slot_stat('aspect_gate')
            loss_pure_slot_factor = _avg_pure_slot_stat('factor')
            loss_pure_slot_delta = _avg_pure_slot_stat('delta')
            loss_pure_slot_role_cls_delta = _avg_pure_slot_stat('role_cls_delta')
            loss_pure_slot_role_ctr_delta = _avg_pure_slot_stat('role_ctr_delta')
            loss_pure_slot_role_cls_logit_delta = _avg_pure_slot_stat('role_cls_logit_delta')
            loss_pure_slot_role_ctr_logit_delta = _avg_pure_slot_stat('role_ctr_logit_delta')
            loss_pure_slot_prior = _avg_pure_slot_stat('prior')
            loss_pure_slot_fg_bg_contrast = _avg_pure_slot_stat('fg_bg_contrast')
            loss_pure_slot_bd_bg_contrast = _avg_pure_slot_stat('bd_bg_contrast')
            loss_pure_slot_aux = _avg_pure_slot_stat('aux_loss')
            loss_pure_slot_role_balance = _avg_pure_slot_stat('role_balance_loss')
        if (self.pure_slot_cls_aux_loss_weight > 0 and
                pos_pure_slot_cls_logit is not None and len(pos_inds) > 0):
            if pos_pure_slot_cls_logit.dim() == 2:
                pos_slot_logit = pos_pure_slot_cls_logit.gather(
                    1, flatten_labels[pos_inds].reshape(-1, 1)).reshape(-1)
            else:
                pos_slot_logit = pos_pure_slot_cls_logit.reshape(-1)
            pos_slot_target = torch.ones_like(pos_slot_logit)
            pos_slot_loss = F.binary_cross_entropy_with_logits(
                pos_slot_logit, pos_slot_target, reduction='mean')
            neg_slot_loss = pos_slot_loss.sum() * 0
            neg_slot_prob = pos_slot_loss.new_tensor(0.0)
            neg_inds = (flatten_labels == bg_class_ind).nonzero().reshape(-1)
            if len(neg_inds) > 0:
                neg_slot_logit = flatten_pure_slot_cls_logit[neg_inds].reshape(-1)
                neg_slot_target = torch.zeros_like(neg_slot_logit)
                neg_slot_loss = F.binary_cross_entropy_with_logits(
                    neg_slot_logit, neg_slot_target, reduction='mean')
                neg_slot_prob = neg_slot_logit.detach().sigmoid().mean()
            loss_pure_slot_cls_aux = self.pure_slot_cls_aux_loss_weight * (
                pos_slot_loss +
                max(self.pure_slot_cls_aux_neg_weight, 0.0) * neg_slot_loss)
            loss_pure_slot_cls_aux_pos = pos_slot_logit.detach().sigmoid().mean()
            loss_pure_slot_cls_aux_neg = neg_slot_prob.detach()
            loss_pure_slot_cls_aux_gap = (
                loss_pure_slot_cls_aux_pos - loss_pure_slot_cls_aux_neg).detach()
        if (self.pure_slot_ctr_aux_loss_weight > 0 and
                pos_pure_slot_ctr_logit is not None and len(pos_inds) > 0):
            pos_slot_target = pos_centerness_targets.detach().clamp(0.0, 1.0).reshape(-1)
            target_power = max(self.pure_slot_ctr_aux_target_power, 1e-6)
            if target_power != 1.0:
                pos_slot_target = pos_slot_target.pow(target_power)
            pos_slot_logit = pos_pure_slot_ctr_logit.reshape(-1)
            pos_slot_loss = F.binary_cross_entropy_with_logits(
                pos_slot_logit, pos_slot_target, reduction='mean')
            neg_slot_loss = pos_slot_loss.sum() * 0
            neg_slot_prob = pos_slot_loss.new_tensor(0.0)
            neg_inds = (flatten_labels == bg_class_ind).nonzero().reshape(-1)
            if len(neg_inds) > 0:
                neg_slot_logit = flatten_pure_slot_ctr_logit[neg_inds].reshape(-1)
                neg_slot_target = torch.zeros_like(neg_slot_logit)
                neg_slot_loss = F.binary_cross_entropy_with_logits(
                    neg_slot_logit, neg_slot_target, reduction='mean')
                neg_slot_prob = neg_slot_logit.detach().sigmoid().mean()
            loss_pure_slot_ctr_aux = self.pure_slot_ctr_aux_loss_weight * (
                pos_slot_loss +
                max(self.pure_slot_ctr_aux_neg_weight, 0.0) * neg_slot_loss)
            loss_pure_slot_ctr_aux_pos = pos_slot_logit.detach().sigmoid().mean()
            loss_pure_slot_ctr_aux_neg = neg_slot_prob.detach()
            loss_pure_slot_ctr_aux_gap = (
                loss_pure_slot_ctr_aux_pos - loss_pure_slot_ctr_aux_neg).detach()
            loss_pure_slot_ctr_aux_target = pos_slot_target.mean().detach()
        if getattr(self, '_m2_grid_stats', None):
            def _avg_stat(key):
                vals = [s[key].to(device=flatten_bbox_preds.device) for s in self._m2_grid_stats]
                return torch.stack([v.reshape(()) for v in vals]).mean()
            loss_m2_z_mean = _avg_stat('z_mean')
            loss_m2_z_std = _avg_stat('z_std')
            loss_m2_delta_mean = _avg_stat('delta_mean')
            loss_m2_delta_std = _avg_stat('delta_std')
            loss_m2_delta_l2 = _avg_stat('delta_l2')
            loss_m2_gamma = _avg_stat('gamma')
            loss_m2_delta_ratio = _avg_stat('ratio')
            loss_m2_grid_oob = _avg_stat('oob')
            loss_m2_boundary_entropy = _avg_stat('boundary_entropy')
            loss_m2_boundary_width = _avg_stat('boundary_width')
            loss_m2_boundary_oob = _avg_stat('boundary_oob')
            loss_m2_weak_boundary_kl = _avg_stat('weak_boundary_kl')
            loss_m2_weak_boundary_peak = _avg_stat('weak_boundary_peak')
            loss_m2_weak_boundary = _avg_stat('weak_loss')

        if len(pos_inds) > 0:
            pos_points = flatten_points[pos_inds]
            pos_level_ids = flatten_level_ids[pos_inds]
            pos_img_ids = flatten_img_ids[pos_inds]
            pos_labels = flatten_labels[pos_inds]

            pos_decoded_angle_preds = self.angle_coder.decode(
                pos_angle_preds, keepdim=True)

            # Before AR-WS coupling starts, keep the original standalone
            # angle behavior so early HBox regression does not destabilize theta.
            ar_ws_active = (self.use_ar_residual_ws and
                            self._current_epoch() >= self.ar_ws_start_epoch)
            if (self.use_standalone_angle and
                    (self.ar_detach_angle_from_bbox or not ar_ws_active)):
                pos_decoded_angle_preds = pos_decoded_angle_preds.detach()

            if self.rotation_agnostic_classes:
                pos_agnostic_mask = self._get_rotation_agnostic_mask(
                    pos_labels)
                pos_decoded_angle_preds[pos_agnostic_mask] = 0
                target_mask = torch.abs(
                    pos_angle_targets[pos_agnostic_mask]) < torch.pi / 4
                pos_angle_targets[pos_agnostic_mask] = torch.where(
                    target_mask, 0, -torch.pi / 2)

            pos_bbox_preds = torch.cat(
                [pos_bbox_preds, pos_decoded_angle_preds], dim=-1)
            pos_bbox_targets = torch.cat([pos_bbox_targets, pos_angle_targets],
                                         dim=-1)

            pos_decoded_bbox_preds = self.bbox_coder.decode(
                pos_points, pos_bbox_preds)
            pos_decoded_bbox_targets = self.bbox_coder.decode(
                pos_points, pos_bbox_targets)

            bbox_loss_weight = pos_centerness_targets
            bbox_loss_denorm = centerness_denorm
            if (self.use_geometry_positive_reweight and self.geometry_pos_reweight_bbox and
                    pos_geometry_supervision_weight is not None):
                bbox_loss_weight = pos_centerness_targets * pos_geometry_supervision_weight.reshape(-1)
                bbox_loss_denorm = max(reduce_mean(bbox_loss_weight.sum().detach()), 1e-6)

            # HBB-supervision
            if self.use_circumiou_loss:
                # Works with random rotation where targets are OBBs
                loss_bbox = self.loss_bbox(
                    *self.nested_projection(pos_decoded_bbox_preds,
                                            pos_decoded_bbox_targets),
                    weight=bbox_loss_weight,
                    avg_factor=bbox_loss_denorm)
            else:
                # Targets are supposed to be HBBs
                target_mask = torch.logical_or(
                    pos_decoded_bbox_targets[:, -1] == 0,
                    pos_decoded_bbox_targets[:, -1] == -torch.pi / 2)
                loss_bbox = self.loss_bbox(
                    self.obb2xyxy(pos_decoded_bbox_preds[target_mask]),
                    self.obb2xyxy(pos_decoded_bbox_targets[target_mask]),
                    weight=bbox_loss_weight[target_mask],
                    avg_factor=bbox_loss_denorm * target_mask.sum() /
                    target_mask.numel())

            loss_centerness = self.loss_centerness(
                pos_centerness, pos_centerness_targets, avg_factor=num_pos)

            # Self-supervision
            # Aggregate targets of the same bbox based on their identical bid
            bid, idx = torch.unique(pos_bid_targets, return_inverse=True)
            compacted_bid_targets = torch.empty_like(bid).index_reduce_(
                0, idx, pos_bid_targets, 'mean', include_self=False)

            # Generate a mask to eliminate bboxes without correspondence
            # (bcnt is supposed to be 3, for ori, rot, and flp)
            _, bidx, bcnt = torch.unique(
                compacted_bid_targets.long(),
                return_inverse=True,
                return_counts=True)
            bmsk = bcnt[bidx] == 3

            # The reduce all sample points of each object
            compacted_angle_targets = torch.empty_like(bid).index_reduce_(
                0, idx, pos_angle_targets[:, 0], 'mean',
                include_self=False)[bmsk].view(-1, 3)
            compacted_angle_preds = torch.empty(
                *bid.shape, pos_angle_preds.shape[-1],
                device=bid.device).index_reduce_(
                    0, idx, pos_angle_preds, 'mean',
                    include_self=False)[bmsk].view(-1, 3,
                                                   pos_angle_preds.shape[-1])

            compacted_angle_preds = self.angle_coder.decode(
                compacted_angle_preds, keepdim=False)
            if self.use_ar_ss:
                compacted_ar_angle_targets = torch.empty_like(bid).index_reduce_(
                    0, idx, pos_ar_angle_targets[:, 0], 'mean',
                    include_self=False)[bmsk].view(-1, 3)
                compacted_ar_quality_targets = torch.empty_like(bid).index_reduce_(
                    0, idx, pos_ar_quality_targets[:, 0], 'mean',
                    include_self=False)[bmsk].view(-1, 3)
                compacted_ar_aux_angle_targets = torch.empty_like(bid).index_reduce_(
                    0, idx, pos_ar_aux_angle_targets[:, 0], 'mean',
                    include_self=False)[bmsk].view(-1, 3)
                compacted_ar_aux_quality_targets = torch.empty_like(bid).index_reduce_(
                    0, idx, pos_ar_aux_quality_targets[:, 0], 'mean',
                    include_self=False)[bmsk].view(-1, 3)
                d_ang_ar = compacted_angle_preds - compacted_ar_angle_targets
                d_ang_ar = (d_ang_ar + torch.pi / 2) % torch.pi - torch.pi / 2
                compacted_geo_supervision_weight = None
                if (self.use_geometry_positive_reweight and self.geometry_pos_reweight_ss and
                        pos_geometry_supervision_weight is not None):
                    compacted_geo_supervision_weight = self._mean_reduce(
                        pos_geometry_supervision_weight.reshape(-1), idx, bid, bmsk).view(-1, 3).clamp(
                            min=self.geometry_pos_weight_min, max=1.0)
                if self.use_ar_self_supervised:
                    # In the true end-to-end variant there is no external AR
                    # angle target.  Use only the known view transform between
                    # the original, rotated, and flipped samples.  The HBox
                    # geometry loss anchors the angle branch while this term
                    # prevents view-dependent angle drift.
                    d_res_rot = wrap_pi_half(
                        (compacted_angle_preds[:, 0] -
                         compacted_angle_preds[:, 1]) -
                        (compacted_angle_targets[:, 0] -
                         compacted_angle_targets[:, 1]))
                    d_res_flp = wrap_pi_half(
                        compacted_angle_preds[:, 0] +
                        compacted_angle_preds[:, 2] -
                        compacted_angle_targets[:, 0] -
                        compacted_angle_targets[:, 2])
                    d_res_view = torch.cat([d_res_rot, d_res_flp], dim=0)
                    loss_res_reg = d_res_view.sum() * 0
                    loss_res_view = self.loss_ar_res_view(
                        d_res_view, torch.zeros_like(d_res_view))
                    loss_symmetry_ss = self._ar_residual_factor() * (
                        loss_res_reg + loss_res_view)
                self_loss_symmetry_ss = (
                    loss_symmetry_ss if self.use_ar_self_supervised else None)
                if self.use_ar_residual_ws:
                    loss_factor = self._ar_residual_factor()
                    loss_weight = None
                    if self.use_ar_quality_weight:
                        loss_weight = compacted_ar_quality_targets.clamp(
                            min=self.ar_quality_weight_min, max=1.0)
                    if compacted_geo_supervision_weight is not None:
                        loss_weight = compacted_geo_supervision_weight if loss_weight is None else (
                            loss_weight * compacted_geo_supervision_weight).clamp(
                                min=self.geometry_pos_weight_min * self.ar_quality_weight_min, max=1.0)
                    loss_res_reg = self.loss_ar_ss(
                        d_ang_ar, torch.zeros_like(d_ang_ar), weight=loss_weight)
                    d_res_rot = d_ang_ar[:, 0] - d_ang_ar[:, 1]
                    d_res_flp = d_ang_ar[:, 0] + d_ang_ar[:, 2]
                    d_res_view = torch.cat([d_res_rot, d_res_flp], dim=0)
                    d_res_view = (d_res_view + torch.pi / 2) % torch.pi - torch.pi / 2
                    view_weight = None
                    if self.use_ar_quality_weight:
                        q_rot = torch.minimum(loss_weight[:, 0], loss_weight[:, 1])
                        q_flp = torch.minimum(loss_weight[:, 0], loss_weight[:, 2])
                        view_weight = torch.cat([q_rot, q_flp], dim=0)
                    loss_res_view = self.loss_ar_res_view(
                        d_res_view, torch.zeros_like(d_res_view), weight=view_weight)
                    loss_symmetry_ss = loss_factor * (loss_res_reg + loss_res_view)
                    if self_loss_symmetry_ss is not None:
                        loss_symmetry_ss = self_loss_symmetry_ss
                    if self.use_ar_aux_loss:
                        d_ang_aux = wrap_pi_half(
                            compacted_angle_preds - compacted_ar_aux_angle_targets)
                        aux_weight = compacted_ar_aux_quality_targets.clamp(
                            min=self.ar_aux_quality_weight_min, max=1.0)
                        if self.ar_aux_consistency_thr_deg > 0:
                            thr = math.radians(self.ar_aux_consistency_thr_deg)
                            consistency = wrap_pi_half(
                                compacted_ar_aux_angle_targets -
                                compacted_ar_angle_targets).abs()
                            consistency_weight = (1.0 - consistency / thr).clamp(
                                min=0.0, max=1.0)
                            aux_weight = aux_weight * consistency_weight
                        if self.ar_aux_aspect_thr > 0:
                            compacted_aux_wh = self._mean_reduce(
                                pos_decoded_bbox_targets[:, 2:4].abs(), idx, bid,
                                bmsk, (2,)).view(-1, 3, 2).clamp(min=1.0)
                            aux_aspect = (
                                compacted_aux_wh.max(dim=-1).values /
                                compacted_aux_wh.min(dim=-1).values)
                            aspect_weight = (
                                (aux_aspect - self.ar_aux_aspect_thr) /
                                max(self.ar_aux_aspect_thr, 1e-6)).clamp(
                                    min=0.0, max=1.0)
                            aux_weight = aux_weight * aspect_weight
                        loss_ar_aux = self.loss_ar_aux(
                            d_ang_aux, torch.zeros_like(d_ang_aux),
                            weight=aux_weight.detach())
                        loss_symmetry_ss = loss_symmetry_ss + loss_ar_aux
                    if (self.use_axis_token_transformer and
                            self.axis_token_transformer is not None and
                            self._cached_axis_feats is not None and
                            self._current_epoch() >= self.axis_start_epoch and
                            compacted_angle_preds.numel() > 0):
                        compacted_centers = self._mean_reduce(
                            pos_decoded_bbox_targets[:, :2], idx, bid, bmsk, (2,)).view(-1, 3, 2)
                        compacted_wh = self._mean_reduce(
                            pos_decoded_bbox_targets[:, 2:4].abs(), idx, bid, bmsk, (2,)).view(-1, 3, 2)
                        compacted_pred_centers = self._mean_reduce(
                            pos_decoded_bbox_preds[:, :2], idx, bid, bmsk, (2,)).view(-1, 3, 2)
                        compacted_pred_wh = self._mean_reduce(
                            pos_decoded_bbox_preds[:, 2:4].abs(), idx, bid, bmsk, (2,)).view(-1, 3, 2)
                        if pos_centerness.dim() == 1:
                            compacted_centerness_preds = self._mean_reduce(
                                pos_centerness.sigmoid(), idx, bid, bmsk).view(-1, 3)
                        else:
                            compacted_centerness_preds = self._mean_reduce(
                                pos_centerness.sigmoid(), idx, bid, bmsk,
                                (pos_centerness.shape[-1],)).view(-1, 3)
                        compacted_geometry_quality_preds = None
                        if pos_geometry_quality is not None:
                            compacted_geometry_quality_preds = self._mean_reduce(
                                pos_geometry_quality.sigmoid(), idx, bid, bmsk).view(-1, 3)
                        compacted_axis_candidate_quality_preds = None
                        if flatten_axis_candidate_quality is not None:
                            pos_axis_candidate_quality = flatten_axis_candidate_quality[pos_inds]
                            compacted_axis_candidate_quality_preds = self._mean_reduce(
                                pos_axis_candidate_quality.sigmoid(), idx, bid, bmsk).view(-1, 3)
                        compacted_img_ids = self._mean_reduce(
                            pos_img_ids.to(pos_points.dtype), idx, bid, bmsk).view(-1, 3).round().long()
                        compacted_level_ids = self._mean_reduce(
                            pos_level_ids.to(pos_points.dtype), idx, bid, bmsk).view(-1, 3).round().long()
                        flat_target_centers = compacted_centers.reshape(-1, 2)
                        flat_target_wh = compacted_wh.reshape(-1, 2).clamp(min=1.0)
                        flat_pred_centers = compacted_pred_centers.reshape(-1, 2)
                        flat_pred_wh = compacted_pred_wh.reshape(-1, 2).clamp(min=1.0)
                        if self.use_ar_self_supervised:
                            # SAT samples from the trainable AR prediction,
                            # never from a precomputed teacher file.
                            flat_teacher = compacted_angle_preds.reshape(-1).detach()
                        else:
                            flat_teacher = compacted_ar_angle_targets.reshape(-1).detach()
                        flat_pred = compacted_angle_preds.reshape(-1).detach()
                        flat_img_ids = compacted_img_ids.reshape(-1)
                        flat_level_ids = compacted_level_ids.reshape(-1)
                        flat_refine_centers = flat_pred_centers if self.use_axis_refine_head else flat_target_centers
                        flat_refine_wh = flat_pred_wh if self.use_axis_refine_head else flat_target_wh
                        if self.axis_refine_detach_geometry:
                            flat_refine_centers = flat_refine_centers.detach()
                            flat_refine_wh = flat_refine_wh.detach()
                        flat_active_segments = self._axis_active_segments(flat_refine_wh, flat_level_ids)
                        flat_geometry_reliability = self._axis_geometry_reliability(flat_refine_wh, flat_level_ids)
                        probe_base_geom_rel_mean = flat_geometry_reliability.detach().mean()
                        probe_num_axis_samples = flat_geometry_reliability.new_tensor(
                            float(flat_geometry_reliability.numel())).detach()
                        probe_geom_rel_min = flat_geometry_reliability.detach().min()
                        probe_geom_rel_max = flat_geometry_reliability.detach().max()
                        probe_active_seg_min = flat_active_segments.detach().float().min()
                        probe_active_seg_max = flat_active_segments.detach().float().max()
                        flat_sampling_angles = self._axis_sampling_angles(flat_teacher, flat_pred)
                        axis_out = self.axis_token_transformer(
                            self._cached_axis_feats, flat_refine_centers, flat_refine_wh,
                            flat_sampling_angles, flat_img_ids, flat_level_ids,
                            active_segments=flat_active_segments.clamp(min=1),
                            segment_dropout_weight=flat_geometry_reliability)
                        slot_rel_blend = min(max(self.axis_slot_reliability_blend, 0.0), 1.0)
                        if slot_rel_blend > 0:
                            slot_rel_terms = []
                            slot_rel_source = self.axis_slot_reliability_source.lower()
                            if slot_rel_source in ('object', 'both', 'max') and 'object_slot_quality' in axis_out:
                                slot_rel_terms.append(
                                    axis_out['object_slot_quality'].view(-1, 3).detach().clamp(0, 1))
                            if slot_rel_source in ('region', 'both', 'max') and 'region_slot_quality' in axis_out:
                                slot_rel_terms.append(
                                    axis_out['region_slot_quality'].view(-1, 3).detach().clamp(0, 1))
                            if slot_rel_terms:
                                if slot_rel_source == 'max' and len(slot_rel_terms) > 1:
                                    slot_reliability = torch.stack(slot_rel_terms, dim=0).max(dim=0).values
                                else:
                                    slot_reliability = torch.stack(slot_rel_terms, dim=0).mean(dim=0)
                                slot_reliability = slot_reliability.clamp(
                                    min=min(max(self.axis_slot_reliability_min, 0.0), 1.0),
                                    max=1.0)
                                probe_slot_rel_mean = slot_reliability.mean().detach()
                                flat_geometry_reliability = (
                                    (1.0 - slot_rel_blend) * flat_geometry_reliability +
                                    slot_rel_blend * slot_reliability.reshape(-1).to(
                                        flat_geometry_reliability.dtype)).clamp(0, 1)
                                probe_geom_rel_min = flat_geometry_reliability.detach().min()
                                probe_geom_rel_max = flat_geometry_reliability.detach().max()
                        axis_angles = axis_out['axis_angle'].view(-1, 3)
                        segment_votes = axis_out['segment_votes'].view(
                            -1, 3, self.axis_token_transformer.num_segments)
                        axis_weight = (flat_active_segments > 0).to(axis_angles.dtype).view(-1, 3)
                        geometry_reliability = flat_geometry_reliability.view(-1, 3).to(axis_angles.dtype)
                        teacher_weight = axis_weight * (
                            self.axis_teacher_weight_min +
                            (1.0 - self.axis_teacher_weight_min) * geometry_reliability)
                        strict_reliability = geometry_reliability.clamp(0, 1).pow(
                            self.axis_vote_reliability_power)
                        vote_reliability = (
                            self.axis_vote_weight_min +
                            (1.0 - self.axis_vote_weight_min) * strict_reliability)
                        if self.axis_loss_weight_min > 0:
                            teacher_weight = teacher_weight.clamp(min=self.axis_loss_weight_min)
                        vote_base_weight = axis_weight * vote_reliability.clamp(
                            min=self.axis_vote_weight_min, max=1.0)
                        if (self.use_geometry_positive_reweight and self.geometry_pos_reweight_axis and
                                compacted_geo_supervision_weight is not None):
                            axis_geo_w = compacted_geo_supervision_weight.to(dtype=teacher_weight.dtype)
                            teacher_weight = teacher_weight * axis_geo_w
                            vote_base_weight = vote_base_weight * axis_geo_w
                        axis_angle_target = (
                            compacted_angle_preds.detach()
                            if self.use_ar_self_supervised else
                            compacted_ar_angle_targets)
                        d_axis_teacher = wrap_pi_half(axis_angles - axis_angle_target)
                        segment_weights = axis_out['segment_weights'].view(
                            -1, 3, self.axis_token_transformer.num_segments)
                        d_vote_for_uncertainty = wrap_pi_half(
                            segment_votes - axis_angles.detach().unsqueeze(-1))
                        vote_uncertainty = torch.sqrt(
                            (segment_weights.detach() * d_vote_for_uncertainty.detach().square()).sum(
                                dim=-1).clamp(min=0))
                        uncertainty_weight = torch.exp(
                            -self.axis_uncertainty_angle_scale * vote_uncertainty).clamp(
                                min=self.axis_uncertainty_min_weight, max=1.0)
                        if not self.axis_uncertainty_weighted:
                            uncertainty_weight = torch.ones_like(uncertainty_weight)
                        angle_teacher_weight = teacher_weight * uncertainty_weight
                        loss_axis_teacher = self.loss_axis_teacher(
                            d_axis_teacher, torch.zeros_like(d_axis_teacher), weight=angle_teacher_weight)
                        d_axis_rot = wrap_pi_half(axis_angles[:, 0] - axis_angles[:, 1])
                        d_axis_flp = wrap_pi_half(axis_angles[:, 0] + axis_angles[:, 2])
                        d_axis_view = torch.cat([d_axis_rot, d_axis_flp], dim=0)
                        view_axis_weight = torch.cat([
                            torch.minimum(vote_base_weight[:, 0], vote_base_weight[:, 1]) *
                            torch.minimum(uncertainty_weight[:, 0], uncertainty_weight[:, 1]),
                            torch.minimum(vote_base_weight[:, 0], vote_base_weight[:, 2]) *
                            torch.minimum(uncertainty_weight[:, 0], uncertainty_weight[:, 2])
                        ], dim=0)
                        loss_axis_view = self.loss_axis_view(
                            d_axis_view, torch.zeros_like(d_axis_view), weight=view_axis_weight)
                        d_axis_distill = wrap_pi_half(compacted_angle_preds - axis_angles.detach())
                        loss_axis_distill = self.loss_axis_distill(
                            d_axis_distill, torch.zeros_like(d_axis_distill), weight=angle_teacher_weight)
                        loss_axis_residual_consistency = loss_axis_teacher.sum() * 0
                        if self.axis_residual_consistency:
                            pred_ref = compacted_angle_preds.detach()
                            residual_angles = wrap_pi_half(axis_angles - pred_ref)
                            d_res_rot = wrap_pi_half(residual_angles[:, 0] - residual_angles[:, 1])
                            d_res_flp = wrap_pi_half(residual_angles[:, 0] + residual_angles[:, 2])
                            d_res_view = torch.cat([d_res_rot, d_res_flp], dim=0)
                            res_weight = torch.cat([
                                torch.minimum(angle_teacher_weight[:, 0], angle_teacher_weight[:, 1]),
                                torch.minimum(angle_teacher_weight[:, 0], angle_teacher_weight[:, 2])
                            ], dim=0)
                            loss_axis_residual_consistency = self.loss_axis_view(
                                d_res_view, torch.zeros_like(d_res_view), weight=res_weight)
                            loss_sat_residual_consistency = loss_axis_residual_consistency.detach()
                        loss_axis_k1_segment_consistency = loss_axis_teacher.sum() * 0
                        loss_axis_k1_boundary_consistency = loss_axis_teacher.sum() * 0
                        loss_axis_k1_quality_consistency = loss_axis_teacher.sum() * 0
                        if self.axis_k1_token_consistency:
                            segment_active_mask = axis_out['segment_active_mask'].view(
                                -1, 3, self.axis_token_transformer.num_segments)
                            seg_votes_ori = segment_votes[:, 0]
                            seg_votes_rot = segment_votes[:, 1]
                            seg_votes_flp = segment_votes[:, 2]
                            seg_w_ori = segment_weights[:, 0]
                            seg_w_rot = segment_weights[:, 1]
                            seg_w_flp = segment_weights[:, 2]
                            seg_mask_ori = segment_active_mask[:, 0]
                            seg_mask_rot = segment_active_mask[:, 1]
                            seg_mask_flp = segment_active_mask[:, 2]
                            if self.axis_k1_flip_reverse_segments:
                                seg_votes_flp = torch.flip(seg_votes_flp, dims=[1])
                                seg_w_flp = torch.flip(seg_w_flp, dims=[1])
                                seg_mask_flp = torch.flip(seg_mask_flp, dims=[1])
                            d_seg_rot = wrap_pi_half(seg_votes_ori - seg_votes_rot)
                            d_seg_flp = wrap_pi_half(seg_votes_ori + seg_votes_flp)
                            seg_pair_w_rot = torch.minimum(seg_w_ori, seg_w_rot).detach()
                            seg_pair_w_flp = torch.minimum(seg_w_ori, seg_w_flp).detach()
                            seg_pair_w_rot = seg_pair_w_rot * torch.minimum(seg_mask_ori, seg_mask_rot)
                            seg_pair_w_flp = seg_pair_w_flp * torch.minimum(seg_mask_ori, seg_mask_flp)
                            view_w_rot = torch.minimum(
                                angle_teacher_weight[:, 0], angle_teacher_weight[:, 1]).detach().unsqueeze(-1)
                            view_w_flp = torch.minimum(
                                angle_teacher_weight[:, 0], angle_teacher_weight[:, 2]).detach().unsqueeze(-1)
                            seg_pair_w_rot = seg_pair_w_rot * view_w_rot
                            seg_pair_w_flp = seg_pair_w_flp * view_w_flp
                            d_seg_view = torch.cat([d_seg_rot, d_seg_flp], dim=0)
                            seg_pair_w = torch.cat([seg_pair_w_rot, seg_pair_w_flp], dim=0)
                            loss_axis_k1_segment_consistency = self.loss_axis_view(
                                d_seg_view, torch.zeros_like(d_seg_view), weight=seg_pair_w)
                            loss_sat_k1_segment_consistency = loss_axis_k1_segment_consistency.detach()

                            boundary = axis_out['segment_boundary_delta'].view(
                                -1, 3, self.axis_token_transformer.num_segments, 2)
                            b_ori = boundary[:, 0]
                            b_rot = boundary[:, 1]
                            b_flp = boundary[:, 2]
                            if self.axis_k1_flip_reverse_segments:
                                b_flp = torch.flip(b_flp, dims=[1])
                            boundary_diff = torch.cat([b_ori - b_rot, b_ori - b_flp], dim=0)
                            boundary_pair_w = torch.cat(
                                [seg_pair_w_rot, seg_pair_w_flp], dim=0).unsqueeze(-1)
                            loss_axis_k1_boundary_consistency = self.loss_axis_boundary(
                                boundary_diff, torch.zeros_like(boundary_diff),
                                weight=boundary_pair_w)
                            loss_sat_k1_boundary_consistency = loss_axis_k1_boundary_consistency.detach()

                            w_rot_diff = seg_w_ori - seg_w_rot.detach()
                            w_flp_diff = seg_w_ori - seg_w_flp.detach()
                            weight_diff = torch.cat([w_rot_diff, w_flp_diff], dim=0)
                            loss_weight_cons = self.loss_axis_quality(
                                weight_diff, torch.zeros_like(weight_diff),
                                weight=seg_pair_w.detach())
                            axis_quality_view = axis_out['axis_quality'].view(-1, 3)
                            q_rot_diff = axis_quality_view[:, 0] - axis_quality_view[:, 1].detach()
                            q_flp_diff = axis_quality_view[:, 0] - axis_quality_view[:, 2].detach()
                            quality_diff = torch.cat([q_rot_diff, q_flp_diff], dim=0)
                            quality_view_w = torch.cat([
                                torch.minimum(angle_teacher_weight[:, 0], angle_teacher_weight[:, 1]),
                                torch.minimum(angle_teacher_weight[:, 0], angle_teacher_weight[:, 2])
                            ], dim=0).detach()
                            loss_box_quality_cons = self.loss_axis_quality(
                                quality_diff, torch.zeros_like(quality_diff),
                                weight=quality_view_w)
                            loss_axis_k1_quality_consistency = (
                                loss_weight_cons + loss_box_quality_cons)
                            loss_sat_k1_quality_consistency = loss_axis_k1_quality_consistency.detach()
                        d_vote = wrap_pi_half(segment_votes - axis_angles.detach().unsqueeze(-1))
                        vote_weight = axis_out['segment_active_mask'].view(
                            -1, 3, self.axis_token_transformer.num_segments) * vote_base_weight.unsqueeze(-1)
                        loss_axis_vote = self.loss_axis_vote(
                            d_vote, torch.zeros_like(d_vote), weight=vote_weight)
                        loss_axis_center = loss_axis_teacher.sum() * 0
                        loss_axis_wh = loss_axis_teacher.sum() * 0
                        loss_axis_quality = loss_axis_teacher.sum() * 0
                        loss_axis_score_quality = loss_axis_teacher.sum() * 0
                        loss_axis_base_iou_identity = loss_axis_teacher.sum() * 0
                        loss_axis_k2_ws_condition = loss_axis_teacher.sum() * 0
                        loss_axis_k3_short_axis = loss_axis_teacher.sum() * 0
                        loss_axis_k7_decoupled = loss_axis_teacher.sum() * 0
                        loss_axis_object_quality = loss_axis_teacher.sum() * 0
                        if self.use_axis_refine_head:
                            center_delta = axis_out['center_delta'].view(-1, 3, 2)
                            log_wh_delta = axis_out['log_wh_delta'].view(-1, 3, 2)
                            flat_center_diff = flat_target_centers - flat_refine_centers
                            angle_for_refine = flat_sampling_angles.detach()
                            axis_u = torch.stack([
                                torch.cos(angle_for_refine), torch.sin(angle_for_refine)
                            ], dim=-1)
                            axis_v = torch.stack([
                                -torch.sin(angle_for_refine), torch.cos(angle_for_refine)
                            ], dim=-1)
                            norm_major = flat_refine_wh.max(dim=-1).values.clamp(min=1.0)
                            norm_minor = flat_refine_wh.min(dim=-1).values.clamp(min=1.0)
                            target_center_delta = torch.stack([
                                (flat_center_diff * axis_u).sum(dim=-1) / norm_major,
                                (flat_center_diff * axis_v).sum(dim=-1) / norm_minor
                            ], dim=-1).clamp(
                                min=-self.axis_token_transformer.max_center_delta,
                                max=self.axis_token_transformer.max_center_delta).view(-1, 3, 2)
                            target_log_wh_delta = torch.log(
                                flat_target_wh / flat_refine_wh.clamp(min=1.0)).clamp(
                                    min=-self.axis_token_transformer.max_log_wh_delta,
                                    max=self.axis_token_transformer.max_log_wh_delta).view(-1, 3, 2)
                            raw_segment_boundary = axis_out['segment_boundary_delta'].view(
                                -1, 3, self.axis_token_transformer.num_segments, 2)
                            boundary_disagreement = raw_segment_boundary.detach().std(dim=2).mean(dim=-1)
                            aspect = (flat_refine_wh.max(dim=-1).values /
                                      flat_refine_wh.min(dim=-1).values.clamp(min=1.0)).view(-1, 3)
                            aspect_ambiguity = torch.exp(-aspect.log().abs()).detach()
                            axis_quality_for_gate = axis_out['axis_quality'].view(-1, 3).detach()
                            geo_uncertainty = (
                                vote_uncertainty.detach() +
                                self.axis_uncertainty_boundary_weight * boundary_disagreement +
                                self.axis_uncertainty_aspect_weight * aspect_ambiguity +
                                self.axis_uncertainty_quality_weight * (1.0 - axis_quality_for_gate))
                            if self.axis_use_uncertainty_gate:
                                refine_lambda = self.axis_gate_min + (
                                    self.axis_gate_max - self.axis_gate_min) * torch.sigmoid(
                                        self.axis_gate_scale * (geo_uncertainty - self.axis_gate_center))
                            else:
                                refine_lambda = torch.ones_like(teacher_weight)
                            base_iou_protect_gate = None
                            base_iou_protect_scale = None
                            if self.axis_use_base_iou_protect:
                                with torch.no_grad():
                                    base_rbox_for_protect = torch.cat([
                                        flat_refine_centers, flat_refine_wh, flat_sampling_angles[:, None]
                                    ], dim=-1)
                                    target_rbox_for_protect = torch.cat([
                                        flat_target_centers, flat_target_wh, flat_teacher[:, None]
                                    ], dim=-1)
                                    base_iou_for_protect = self._axis_pair_iou(
                                        base_rbox_for_protect, target_rbox_for_protect).view(-1, 3).clamp(0, 1)
                                    base_iou_protect_gate = torch.sigmoid(
                                        (base_iou_for_protect - self.axis_base_iou_protect_thr) /
                                        max(self.axis_base_iou_protect_tau, 1e-6))
                                    protect_min = min(max(self.axis_base_iou_protect_min, 0.0), 1.0)
                                    base_iou_protect_scale = (
                                        1.0 - base_iou_protect_gate * (1.0 - protect_min)).detach()
                                    loss_sat_base_iou_protect = base_iou_protect_gate.mean().detach()
                                    loss_sat_base_iou = base_iou_for_protect.mean().detach()
                            if (base_iou_protect_gate is not None and
                                    self.axis_base_iou_identity_target_blend > 0):
                                target_blend = min(max(self.axis_base_iou_identity_target_blend, 0.0), 1.0)
                                target_identity_scale = (
                                    1.0 - target_blend * base_iou_protect_gate).detach().unsqueeze(-1)
                                target_center_delta = target_center_delta * target_identity_scale
                                target_log_wh_delta = target_log_wh_delta * target_identity_scale
                            refine_weight = teacher_weight.detach().unsqueeze(-1) * refine_lambda.detach().unsqueeze(-1)
                            if base_iou_protect_scale is not None:
                                refine_weight = refine_weight * base_iou_protect_scale.unsqueeze(-1)
                            loss_axis_center = self.loss_axis_center(
                                center_delta, target_center_delta, weight=refine_weight)
                            loss_axis_wh = self.loss_axis_wh(
                                log_wh_delta, target_log_wh_delta, weight=refine_weight)
                            if (base_iou_protect_gate is not None and
                                    self.axis_base_iou_identity_weight > 0):
                                identity_weight = (
                                    teacher_weight.detach() * base_iou_protect_gate.detach()).unsqueeze(-1)
                                loss_axis_base_iou_identity = (
                                    self.loss_axis_center(
                                        center_delta, torch.zeros_like(center_delta),
                                        weight=identity_weight) +
                                    self.loss_axis_wh(
                                        log_wh_delta, torch.zeros_like(log_wh_delta),
                                        weight=identity_weight))
                            if self.use_axis_boundary_refine and 'boundary_delta' in axis_out:
                                target_minor = flat_target_wh.min(dim=-1).values.clamp(min=1.0)
                                refine_minor = flat_refine_wh.min(dim=-1).values.clamp(min=1.0)
                                target_minor_ratio = target_minor / refine_minor
                                target_short_center = target_center_delta.view(-1, 2)[:, 1]
                                target_left = (target_short_center - 0.5 * target_minor_ratio + 0.5).clamp(
                                    min=-self.axis_token_transformer.max_boundary_delta,
                                    max=self.axis_token_transformer.max_boundary_delta)
                                target_right = (target_short_center + 0.5 * target_minor_ratio - 0.5).clamp(
                                    min=-self.axis_token_transformer.max_boundary_delta,
                                    max=self.axis_token_transformer.max_boundary_delta)
                                target_boundary_delta = torch.stack([
                                    target_left, target_right], dim=-1).view(-1, 3, 2)
                                boundary_delta = axis_out['boundary_delta'].view(-1, 3, 2)
                                loss_axis_boundary = self.loss_axis_boundary(
                                    boundary_delta, target_boundary_delta,
                                    weight=refine_weight * self.axis_boundary_target_weight)
                                loss_axis_wh = loss_axis_wh + loss_axis_boundary
                                loss_sat_boundary = (
                                    boundary_delta.detach() - target_boundary_delta.detach()).abs().mean()
                                loss_sat_boundary_center = (
                                    axis_out['boundary_center_delta'].view(-1, 3).detach() -
                                    target_short_center.view(-1, 3).detach()).abs().mean()
                                target_log_minor_delta = target_minor_ratio.log().clamp(
                                    min=-self.axis_token_transformer.max_log_wh_delta,
                                    max=self.axis_token_transformer.max_log_wh_delta).view(-1, 3)
                                loss_sat_boundary_minor = (
                                    axis_out['boundary_log_minor_delta'].view(-1, 3).detach() -
                                    target_log_minor_delta.detach()).abs().mean()
                                loss_sat_boundary_disagreement = boundary_disagreement.mean().detach()
                            base_iou_quality_target = None
                            iou_quality_target = None
                            delta_quality_target = None
                            if self.axis_use_refined_box_loss:
                                flat_center_delta = center_delta.view(-1, 2)
                                flat_log_wh_delta = log_wh_delta.view(-1, 2)
                                refined_centers = flat_refine_centers + (
                                    flat_center_delta[:, :1] * norm_major[:, None] * axis_u +
                                    flat_center_delta[:, 1:] * norm_minor[:, None] * axis_v)
                                refined_wh = flat_refine_wh * flat_log_wh_delta.exp()
                                refined_center_diff = flat_target_centers - refined_centers
                                refined_center_target = torch.stack([
                                    (refined_center_diff * axis_u).sum(dim=-1) / norm_major,
                                    (refined_center_diff * axis_v).sum(dim=-1) / norm_minor
                                ], dim=-1).view(-1, 3, 2)
                                refined_log_wh_target = torch.log(
                                    flat_target_wh / refined_wh.clamp(min=1.0)).clamp(
                                        min=-self.axis_token_transformer.max_log_wh_delta,
                                        max=self.axis_token_transformer.max_log_wh_delta).view(-1, 3, 2)
                                loss_refined_box = (
                                    self.loss_axis_center(
                                        refined_center_target, torch.zeros_like(refined_center_target),
                                        weight=refine_weight) +
                                    self.loss_axis_wh(
                                        refined_log_wh_target, torch.zeros_like(refined_log_wh_target),
                                        weight=refine_weight))
                                loss_axis_wh = loss_axis_wh + self.axis_refined_box_loss_weight * loss_refined_box
                                with torch.no_grad():
                                    base_rbox = torch.cat([
                                        flat_refine_centers, flat_refine_wh, flat_sampling_angles[:, None]
                                    ], dim=-1)
                                    refined_rbox = torch.cat([
                                        refined_centers, refined_wh, axis_angles.reshape(-1, 1).detach()
                                    ], dim=-1)
                                    target_rbox = torch.cat([
                                        flat_target_centers, flat_target_wh, flat_teacher[:, None]
                                    ], dim=-1)
                                    base_iou = self._axis_pair_iou(base_rbox, target_rbox)
                                    refined_iou = self._axis_pair_iou(refined_rbox, target_rbox)
                                    delta_iou = refined_iou - base_iou
                                    base_iou_quality_target = base_iou.detach().view(-1, 3).clamp(0, 1)
                                    loss_sat_base_iou = base_iou.mean()
                                    loss_sat_refined_iou = refined_iou.mean()
                                    loss_sat_delta_iou = delta_iou.mean()
                                    loss_sat_refine_improve = (delta_iou > 0.01).to(delta_iou.dtype).mean()
                                    loss_sat_refine_hurt = (delta_iou < -0.01).to(delta_iou.dtype).mean()
                                    probe_refined_iou_valid = (refined_iou > 0).to(refined_iou.dtype).mean()
                                    probe_refine_improve_minus_hurt = (
                                        loss_sat_refine_improve - loss_sat_refine_hurt).detach()
                                if self.axis_head_distill:
                                    with torch.no_grad():
                                        base_rbox = torch.cat([
                                            flat_refine_centers, flat_refine_wh, flat_sampling_angles[:, None]
                                        ], dim=-1)
                                        refined_rbox_for_distill = torch.cat([
                                            refined_centers, refined_wh, axis_angles.reshape(-1, 1).detach()
                                        ], dim=-1)
                                        target_rbox = torch.cat([
                                            flat_target_centers, flat_target_wh, flat_teacher[:, None]
                                        ], dim=-1)
                                        base_iou_for_distill = self._axis_pair_iou(base_rbox, target_rbox)
                                        refined_iou_for_distill = self._axis_pair_iou(
                                            refined_rbox_for_distill, target_rbox)
                                        distill_delta = refined_iou_for_distill - base_iou_for_distill
                                        distill_weight = ((distill_delta - self.axis_head_distill_min_delta) /
                                                          max(self.axis_quality_delta_scale, 1e-6)).clamp(0, 1)
                                        if self.axis_head_distill_use_quality:
                                            distill_weight = distill_weight * axis_out['axis_quality'].reshape(-1).detach().clamp(0, 1)
                                        distill_weight = distill_weight.clamp(0, self.axis_head_distill_max_weight)
                                    teacher_centers = refined_centers.detach()
                                    teacher_wh = refined_wh.detach().clamp(min=1.0)
                                    teacher_angle = axis_angles.reshape(-1).detach()
                                    center_delta_to_teacher = teacher_centers - flat_refine_centers
                                    center_target_to_teacher = torch.stack([
                                        (center_delta_to_teacher * axis_u).sum(dim=-1) / norm_major,
                                        (center_delta_to_teacher * axis_v).sum(dim=-1) / norm_minor
                                    ], dim=-1)
                                    wh_target_to_teacher = torch.log(
                                        teacher_wh / flat_refine_wh.clamp(min=1.0)).clamp(
                                            min=-self.axis_token_transformer.max_log_wh_delta,
                                            max=self.axis_token_transformer.max_log_wh_delta)
                                    angle_target_to_teacher = wrap_pi_half(teacher_angle - compacted_angle_preds.reshape(-1))
                                    loss_head_center = F.smooth_l1_loss(
                                        center_target_to_teacher, torch.zeros_like(center_target_to_teacher),
                                        reduction='none', beta=0.05).mean(dim=-1)
                                    loss_head_wh = F.smooth_l1_loss(
                                        wh_target_to_teacher, torch.zeros_like(wh_target_to_teacher),
                                        reduction='none', beta=0.05).mean(dim=-1)
                                    loss_head_angle = F.smooth_l1_loss(
                                        angle_target_to_teacher, torch.zeros_like(angle_target_to_teacher),
                                        reduction='none', beta=0.05)
                                    head_distill_raw = ((loss_head_center + loss_head_wh + loss_head_angle) *
                                                        distill_weight).sum() / distill_weight.sum().clamp(min=1.0)
                                    loss_axis_wh = loss_axis_wh + self.axis_head_distill_weight * head_distill_raw
                                    loss_sat_head_distill = head_distill_raw.detach()
                                    loss_sat_head_distill_weight = distill_weight.mean().detach()
                                if iou_quality_target is not None:
                                    iou_quality_target = iou_quality_target
                                if self.axis_use_refined_box_loss:
                                    pass
                                if iou_quality_target is None:
                                    with torch.no_grad():
                                        base_rbox = torch.cat([
                                            flat_refine_centers, flat_refine_wh, flat_sampling_angles[:, None]
                                        ], dim=-1)
                                        refined_rbox = torch.cat([
                                            refined_centers, refined_wh, axis_angles.reshape(-1, 1).detach()
                                        ], dim=-1)
                                        target_rbox = torch.cat([
                                            flat_target_centers, flat_target_wh, flat_teacher[:, None]
                                        ], dim=-1)
                                        base_iou = self._axis_pair_iou(base_rbox, target_rbox)
                                        refined_iou = self._axis_pair_iou(refined_rbox, target_rbox)
                                        delta_iou = refined_iou - base_iou
                                        base_iou_quality_target = base_iou.detach().view(-1, 3).clamp(0, 1)
                                        iou_quality_target = refined_iou.detach().view(-1, 3).clamp(0, 1)
                                        delta_quality_target = torch.sigmoid(
                                            (delta_iou.detach() - self.axis_quality_delta_margin) /
                                            max(self.axis_quality_delta_scale, 1e-6)).view(-1, 3)
                                else:
                                    base_iou_quality_target = base_iou.detach().view(-1, 3).clamp(0, 1)
                                    iou_quality_target = refined_iou.detach().view(-1, 3).clamp(0, 1)
                                    delta_quality_target = torch.sigmoid(
                                        (delta_iou.detach() - self.axis_quality_delta_margin) /
                                        max(self.axis_quality_delta_scale, 1e-6)).view(-1, 3)
                            axis_quality = axis_out['axis_quality'].view(-1, 3)
                            flat_quality_weight = axis_quality.reshape(-1).detach().clamp(0, 1)
                            k6_geom_weight = flat_quality_weight.new_ones(flat_quality_weight.shape)
                            if self.axis_k6_geometry_consistent_weight:
                                k6_uncertainty = vote_uncertainty.reshape(-1).detach()
                                if 'boundary_disagreement' in locals():
                                    k6_uncertainty = k6_uncertainty + boundary_disagreement.reshape(-1).detach()
                                k6_geom_weight = torch.exp(
                                    -self.axis_k6_uncertainty_scale * k6_uncertainty).clamp(
                                        min=self.axis_k6_min_weight, max=1.0)
                                loss_sat_k6_geom_weight = k6_geom_weight.mean().detach()
                            if (self.axis_k2_ws_condition and self.axis_k2_ws_condition_weight > 0 and
                                    'refined_centers' in locals() and 'refined_wh' in locals()):
                                k2_teacher_centers = refined_centers.detach()
                                k2_teacher_wh = refined_wh.detach().clamp(min=1.0)
                                k2_teacher_angle = axis_angles.reshape(-1).detach()
                                k2_norm_major = flat_pred_wh.detach().max(dim=-1).values.clamp(min=1.0)
                                k2_norm_minor = flat_pred_wh.detach().min(dim=-1).values.clamp(min=1.0)
                                k2_angle_ref = flat_sampling_angles.detach()
                                k2_axis_u = torch.stack([
                                    torch.cos(k2_angle_ref), torch.sin(k2_angle_ref)
                                ], dim=-1)
                                k2_axis_v = torch.stack([
                                    -torch.sin(k2_angle_ref), torch.cos(k2_angle_ref)
                                ], dim=-1)
                                k2_center_diff = k2_teacher_centers - flat_pred_centers
                                k2_center_res = torch.stack([
                                    (k2_center_diff * k2_axis_u).sum(dim=-1) / k2_norm_major,
                                    (k2_center_diff * k2_axis_v).sum(dim=-1) / k2_norm_minor
                                ], dim=-1).clamp(
                                    min=-self.axis_token_transformer.max_center_delta,
                                    max=self.axis_token_transformer.max_center_delta)
                                k2_wh_res = torch.log(
                                    k2_teacher_wh / flat_pred_wh.clamp(min=1.0)).clamp(
                                        min=-self.axis_token_transformer.max_log_wh_delta,
                                        max=self.axis_token_transformer.max_log_wh_delta)
                                k2_angle_res = wrap_pi_half(
                                    k2_teacher_angle - compacted_angle_preds.reshape(-1))
                                k2_quality = axis_quality.reshape(-1).detach().clamp(0, 1).pow(
                                    self.axis_k2_quality_power)
                                k2_gain = torch.sigmoid(
                                    (delta_iou.detach() - self.axis_k2_delta_margin) /
                                    max(self.axis_k2_delta_scale, 1e-6))
                                k2_weight = (
                                    teacher_weight.reshape(-1).detach() * k2_quality * k2_gain * k6_geom_weight).clamp(
                                        min=self.axis_k2_min_weight, max=1.0)
                                k2_center_loss = F.smooth_l1_loss(
                                    k2_center_res, torch.zeros_like(k2_center_res),
                                    reduction='none', beta=0.05).mean(dim=-1)
                                k2_wh_loss = F.smooth_l1_loss(
                                    k2_wh_res, torch.zeros_like(k2_wh_res),
                                    reduction='none', beta=0.05).mean(dim=-1)
                                k2_angle_loss = F.smooth_l1_loss(
                                    k2_angle_res, torch.zeros_like(k2_angle_res),
                                    reduction='none', beta=0.05)
                                k2_raw = (
                                    self.axis_k2_center_weight * k2_center_loss +
                                    self.axis_k2_wh_weight * k2_wh_loss +
                                    self.axis_k2_angle_weight * k2_angle_loss)
                                loss_axis_k2_ws_condition = (
                                    k2_raw * k2_weight).sum() / k2_weight.sum().clamp(min=1.0)
                                loss_sat_k2_ws_condition = loss_axis_k2_ws_condition.detach()
                                loss_sat_k2_center = k2_center_res.detach().abs().mean()
                                loss_sat_k2_wh = k2_wh_res.detach().abs().mean()
                                loss_sat_k2_angle = k2_angle_res.detach().abs().mean()
                                loss_sat_k2_weight = k2_weight.detach().mean()
                                if self.axis_k7_decoupled_residual and self.axis_k7_decoupled_weight > 0:
                                    major_is_w = flat_pred_wh[:, 0] >= flat_pred_wh[:, 1]
                                    k7_major_res = torch.where(major_is_w, k2_wh_res[:, 0], k2_wh_res[:, 1])
                                    k7_minor_res = torch.where(major_is_w, k2_wh_res[:, 1], k2_wh_res[:, 0])
                                    k7_parallel_res = k2_center_res[:, 0]
                                    k7_perp_res = k2_center_res[:, 1]
                                    k7_major_loss = F.smooth_l1_loss(
                                        k7_major_res, torch.zeros_like(k7_major_res),
                                        reduction='none', beta=0.05)
                                    k7_minor_loss = F.smooth_l1_loss(
                                        k7_minor_res, torch.zeros_like(k7_minor_res),
                                        reduction='none', beta=0.05)
                                    k7_parallel_loss = F.smooth_l1_loss(
                                        k7_parallel_res, torch.zeros_like(k7_parallel_res),
                                        reduction='none', beta=0.05)
                                    k7_perp_loss = F.smooth_l1_loss(
                                        k7_perp_res, torch.zeros_like(k7_perp_res),
                                        reduction='none', beta=0.05)
                                    k7_raw = (
                                        self.axis_k7_major_weight * k7_major_loss +
                                        self.axis_k7_minor_weight * k7_minor_loss +
                                        self.axis_k7_parallel_center_weight * k7_parallel_loss +
                                        self.axis_k7_perp_center_weight * k7_perp_loss)
                                    loss_axis_k7_decoupled = (
                                        k7_raw * k2_weight).sum() / k2_weight.sum().clamp(min=1.0)
                                    loss_sat_k7_decoupled = loss_axis_k7_decoupled.detach()
                                    loss_sat_k7_major = k7_major_res.detach().abs().mean()
                                    loss_sat_k7_minor = k7_minor_res.detach().abs().mean()
                            if (self.axis_k3_short_axis_condition and self.axis_k3_short_axis_weight > 0 and
                                    'refined_centers' in locals() and 'refined_wh' in locals()):
                                k3_teacher_centers = refined_centers.detach()
                                k3_teacher_wh = refined_wh.detach().clamp(min=1.0)
                                k3_pred_wh = flat_pred_wh.clamp(min=1.0)
                                k3_angle_ref = flat_sampling_angles.detach()
                                k3_axis_v = torch.stack([
                                    -torch.sin(k3_angle_ref), torch.cos(k3_angle_ref)
                                ], dim=-1)
                                k3_pred_minor = k3_pred_wh.min(dim=-1).values.clamp(min=1.0)
                                k3_teacher_minor = k3_teacher_wh.min(dim=-1).values.clamp(min=1.0)
                                k3_minor_center_res = (
                                    (k3_teacher_centers - flat_pred_centers) * k3_axis_v).sum(dim=-1) / k3_pred_minor
                                k3_minor_center_res = k3_minor_center_res.clamp(
                                    min=-self.axis_token_transformer.max_center_delta,
                                    max=self.axis_token_transformer.max_center_delta)
                                k3_minor_wh_res = torch.log(k3_teacher_minor / k3_pred_minor).clamp(
                                    min=-self.axis_token_transformer.max_log_wh_delta,
                                    max=self.axis_token_transformer.max_log_wh_delta)
                                k3_quality = axis_quality.reshape(-1).detach().clamp(0, 1).pow(
                                    self.axis_k3_quality_power)
                                k3_gain = torch.sigmoid(
                                    (delta_iou.detach() - self.axis_k3_delta_margin) /
                                    max(self.axis_k3_delta_scale, 1e-6))
                                k3_weight = (
                                    teacher_weight.reshape(-1).detach() * k3_quality * k3_gain * k6_geom_weight).clamp(
                                        min=self.axis_k3_min_weight, max=1.0)
                                k3_center_loss = F.smooth_l1_loss(
                                    k3_minor_center_res, torch.zeros_like(k3_minor_center_res),
                                    reduction='none', beta=0.05)
                                k3_wh_loss = F.smooth_l1_loss(
                                    k3_minor_wh_res, torch.zeros_like(k3_minor_wh_res),
                                    reduction='none', beta=0.05)
                                k3_raw = (
                                    self.axis_k3_minor_center_weight * k3_center_loss +
                                    self.axis_k3_minor_wh_weight * k3_wh_loss)
                                loss_axis_k3_short_axis = (
                                    k3_raw * k3_weight).sum() / k3_weight.sum().clamp(min=1.0)
                                loss_sat_k3_short_axis = loss_axis_k3_short_axis.detach()
                                loss_sat_k3_minor_center = k3_minor_center_res.detach().abs().mean()
                                loss_sat_k3_minor_wh = k3_minor_wh_res.detach().abs().mean()
                                loss_sat_k3_weight = k3_weight.detach().mean()
                            if self.axis_use_quality_soft_fusion_loss:
                                flat_lambda = axis_quality.reshape(-1).clamp(
                                    min=self.axis_quality_fusion_min,
                                    max=self.axis_quality_fusion_max)
                                flat_center_delta = center_delta.view(-1, 2)
                                flat_log_wh_delta = log_wh_delta.view(-1, 2)
                                refined_centers = flat_refine_centers + (
                                    flat_center_delta[:, :1] * norm_major[:, None] * axis_u +
                                    flat_center_delta[:, 1:] * norm_minor[:, None] * axis_v)
                                refined_wh = flat_refine_wh * flat_log_wh_delta.exp()
                                final_centers = flat_refine_centers + flat_lambda[:, None] * (
                                    refined_centers - flat_refine_centers)
                                final_log_wh = flat_lambda[:, None] * torch.log(
                                    refined_wh / flat_refine_wh.clamp(min=1.0)).clamp(
                                        min=-self.axis_token_transformer.max_log_wh_delta,
                                        max=self.axis_token_transformer.max_log_wh_delta)
                                final_wh = flat_refine_wh * final_log_wh.exp()
                                final_center_diff = flat_target_centers - final_centers
                                final_center_target = torch.stack([
                                    (final_center_diff * axis_u).sum(dim=-1) / norm_major,
                                    (final_center_diff * axis_v).sum(dim=-1) / norm_minor
                                ], dim=-1).view(-1, 3, 2)
                                final_log_wh_target = torch.log(
                                    flat_target_wh / final_wh.clamp(min=1.0)).clamp(
                                        min=-self.axis_token_transformer.max_log_wh_delta,
                                        max=self.axis_token_transformer.max_log_wh_delta).view(-1, 3, 2)
                                final_fusion_loss = (
                                    self.loss_axis_center(
                                        final_center_target, torch.zeros_like(final_center_target),
                                        weight=teacher_weight.detach().unsqueeze(-1)) +
                                    self.loss_axis_wh(
                                        final_log_wh_target, torch.zeros_like(final_log_wh_target),
                                        weight=teacher_weight.detach().unsqueeze(-1)))
                                loss_axis_wh = loss_axis_wh + (
                                    self.axis_quality_soft_fusion_loss_weight * final_fusion_loss)
                            loss_sat_refine_lambda = refine_lambda.detach().mean()
                            center_err = target_center_delta.detach().norm(dim=-1)
                            wh_err = target_log_wh_delta.detach().abs().mean(dim=-1)
                            angle_err = d_axis_teacher.detach().abs()
                            heuristic_quality_target = torch.exp(-(
                                self.axis_quality_center_scale * center_err +
                                self.axis_quality_wh_scale * wh_err +
                                self.axis_quality_angle_scale * angle_err)).clamp(0, 1)
                            if (self.axis_quality_target_mode in ('base_iou', 'pre_refine_iou') and
                                    base_iou_quality_target is not None):
                                quality_target = base_iou_quality_target
                            elif (self.axis_quality_target_mode in ('base_iou_binary', 'base_iou_rank') and
                                  base_iou_quality_target is not None):
                                quality_target = torch.sigmoid(
                                    (base_iou_quality_target - self.axis_quality_iou_binary_thr) /
                                    max(self.axis_quality_iou_binary_tau, 1e-6))
                            elif (self.axis_quality_target_mode in ('refined_iou', 'sat_iou') and
                                    iou_quality_target is not None):
                                quality_target = iou_quality_target
                            elif (self.axis_quality_target_mode in ('delta_iou', 'improvement') and
                                  delta_quality_target is not None):
                                quality_target = delta_quality_target
                            elif self.axis_quality_target_mode == 'hybrid_iou' and iou_quality_target is not None:
                                quality_target = 0.5 * heuristic_quality_target + 0.5 * iou_quality_target
                            else:
                                quality_target = heuristic_quality_target
                            quality_weight = teacher_weight.detach()
                            if base_iou_protect_gate is not None:
                                quality_min = min(max(self.axis_base_iou_protect_quality_min, 0.0), 1.0)
                                quality_scale = (
                                    1.0 - base_iou_protect_gate * (1.0 - quality_min)).detach()
                                quality_weight = quality_weight * quality_scale
                            if 'object_slot_quality' in axis_out:
                                object_quality_pred = axis_out['object_slot_quality'].view(-1, 3)
                                if self.axis_object_quality_loss_weight > 0:
                                    loss_axis_object_quality = self.loss_axis_quality(
                                        object_quality_pred, quality_target.detach(),
                                        weight=quality_weight)
                                if self.axis_object_quality_target_blend > 0:
                                    object_quality_target = object_quality_pred.detach().clamp(
                                        min=self.axis_object_quality_target_min, max=1.0)
                                    quality_target = (
                                        (1.0 - self.axis_object_quality_target_blend) * quality_target +
                                        self.axis_object_quality_target_blend * object_quality_target).clamp(0, 1)
                                    loss_object_quality_target = object_quality_target.mean().detach()
                            if 'region_slot_role_loss' in axis_out and self.axis_region_slot_role_loss_weight > 0:
                                loss_region_slot_role = axis_out['region_slot_role_loss']
                            if 'region_slot_quality' in axis_out:
                                region_quality_pred = axis_out['region_slot_quality'].view(-1, 3)
                                if self.axis_region_slot_quality_loss_weight > 0:
                                    loss_region_slot_quality = self.loss_axis_quality(
                                        region_quality_pred, quality_target.detach(),
                                        weight=quality_weight)
                                loss_region_slot_quality_target = region_quality_pred.detach().mean()
                                if self.axis_region_slot_quality_score_blend > 0:
                                    region_quality_target = region_quality_pred.detach().clamp(0, 1)
                                    quality_target = (
                                        (1.0 - self.axis_region_slot_quality_score_blend) * quality_target +
                                        self.axis_region_slot_quality_score_blend * region_quality_target).clamp(0, 1)
                            if self.axis_k5_boundary_quality and 'boundary_disagreement' in locals():
                                boundary_uncertainty = boundary_disagreement.detach().clamp(min=0).view(-1, 3)
                                boundary_factor = torch.exp(
                                    -self.axis_k5_boundary_quality_scale * boundary_uncertainty).clamp(0, 1)
                                quality_target = (quality_target * boundary_factor).clamp(0, 1)
                                loss_sat_k5_boundary_quality = quality_target.mean().detach()
                                loss_sat_k5_boundary_uncertainty = boundary_uncertainty.mean().detach()
                            candidate_quality_target = quality_target.detach()
                            if 'region_slot_quality' in axis_out:
                                slot_quality = axis_out['region_slot_quality'].view(-1, 3).detach().clamp(0, 1)
                                if slot_quality.shape == candidate_quality_target.shape:
                                    blend = min(max(self.axis_candidate_quality_target_blend, 0.0), 1.0)
                                    candidate_quality_target = (
                                        (1.0 - blend) * candidate_quality_target + blend * slot_quality).clamp(0, 1)
                            if (self.use_axis_slotsat_recall_scorer and
                                    self.axis_slotsat_recall_loss_weight > 0):
                                slotsat_recall_pred = self._axis_slotsat_recall_score(
                                    axis_out, axis_quality.reshape(-1), flat_refine_wh).view_as(quality_target)
                                slotsat_recall_target = quality_target.detach()
                                slotsat_recall_weight = teacher_weight.detach().clamp(min=0.0, max=1.0)
                                loss_axis_slotsat_recall = self.loss_axis_quality(
                                    slotsat_recall_pred, slotsat_recall_target,
                                    weight=slotsat_recall_weight)
                                loss_axis_slotsat_recall_pred = slotsat_recall_pred.detach().mean()
                                loss_axis_slotsat_recall_target = slotsat_recall_target.detach().mean()
                                pred_flat = slotsat_recall_pred.detach().reshape(-1)
                                tgt_flat = slotsat_recall_target.detach().reshape(-1)
                                pred_centered = pred_flat - pred_flat.mean()
                                tgt_centered = tgt_flat - tgt_flat.mean()
                                denom = pred_centered.norm() * tgt_centered.norm()
                                if denom > 1e-6:
                                    loss_axis_slotsat_recall_corr = (
                                        pred_centered * tgt_centered).sum() / denom
                            if (self.use_axis_candidate_quality and
                                    compacted_axis_candidate_quality_preds is not None and
                                    (self.axis_candidate_quality_loss_weight > 0 or
                                     self.axis_candidate_rank_loss_weight > 0)):
                                candidate_pred = compacted_axis_candidate_quality_preds.clamp(1e-4, 1.0 - 1e-4)
                                candidate_weight = teacher_weight.detach().clamp(min=0.0, max=1.0)
                                if self.axis_candidate_quality_loss_weight > 0:
                                    loss_axis_candidate_quality = self.loss_axis_quality(
                                        candidate_pred, candidate_quality_target, weight=candidate_weight)
                                flat_pred_q = candidate_pred.reshape(-1)
                                flat_tgt_q = candidate_quality_target.reshape(-1)
                                flat_w_q = candidate_weight.reshape(-1)
                                if self.axis_candidate_rank_loss_weight > 0 and flat_pred_q.numel() > 1:
                                    diff_t = flat_tgt_q[:, None] - flat_tgt_q[None, :]
                                    pair_mask = diff_t > self.axis_candidate_quality_margin
                                    if pair_mask.any():
                                        diff_p = flat_pred_q[:, None] - flat_pred_q[None, :]
                                        pair_w = (flat_w_q[:, None] * flat_w_q[None, :]).detach()
                                        rank_raw = F.softplus(-diff_p / 0.10)
                                        loss_axis_candidate_rank = (
                                            rank_raw[pair_mask] * pair_w[pair_mask]).sum() / pair_w[pair_mask].sum().clamp(min=1.0)
                                        loss_axis_candidate_quality_pair_frac = pair_mask.to(flat_pred_q.dtype).mean().detach()
                                loss_axis_candidate_quality_pred = candidate_pred.mean().detach()
                                loss_axis_candidate_quality_target = candidate_quality_target.mean().detach()
                                pred_centered = flat_pred_q.detach() - flat_pred_q.detach().mean()
                                tgt_centered = flat_tgt_q.detach() - flat_tgt_q.detach().mean()
                                denom = pred_centered.norm() * tgt_centered.norm()
                                if denom > 1e-6:
                                    loss_axis_candidate_quality_corr = (
                                        pred_centered * tgt_centered).sum() / denom
                            if (self.axis_decoupled_slot_quality and
                                    'object_slot_fg_purity' in axis_out and
                                    'object_slot_bd_reliability' in axis_out):
                                fg_purity_pred = axis_out['object_slot_fg_purity'].view(-1, 3)
                                bd_reliability_pred = axis_out['object_slot_bd_reliability'].view(-1, 3)
                                if 'base_iou' in locals() and 'refined_iou' in locals():
                                    fg_purity_target = torch.maximum(
                                        base_iou.detach().view(-1, 3),
                                        refined_iou.detach().view(-1, 3)).clamp(0, 1)
                                else:
                                    fg_purity_target = quality_target.detach()
                                bd_reliability_target = quality_target.detach()
                                if self.axis_fg_purity_loss_weight > 0:
                                    loss_axis_fg_purity = self.loss_axis_quality(
                                        fg_purity_pred, fg_purity_target,
                                        weight=teacher_weight.detach())
                                if self.axis_bd_reliability_loss_weight > 0:
                                    loss_axis_bd_reliability = self.loss_axis_quality(
                                        bd_reliability_pred, bd_reliability_target,
                                        weight=teacher_weight.detach())
                                if self.axis_fg_purity_score_blend > 0:
                                    fg_score_target = fg_purity_pred.detach().clamp(
                                        min=self.axis_fg_purity_target_min, max=1.0)
                                    quality_target = (
                                        (1.0 - self.axis_fg_purity_score_blend) * quality_target +
                                        self.axis_fg_purity_score_blend * fg_score_target).clamp(0, 1)
                                    loss_fg_purity_target = fg_purity_target.mean().detach()
                                if self.axis_bd_reliability_quality_blend > 0:
                                    bd_quality_target = bd_reliability_pred.detach().clamp(
                                        min=self.axis_bd_reliability_target_min, max=1.0)
                                    quality_target = (
                                        (1.0 - self.axis_bd_reliability_quality_blend) * quality_target +
                                        self.axis_bd_reliability_quality_blend * bd_quality_target).clamp(0, 1)
                                    loss_bd_reliability_target = bd_reliability_target.mean().detach()
                            loss_axis_quality = self.loss_axis_quality(
                                axis_quality, quality_target, weight=quality_weight)
                            probe_axis_quality_gt_05 = (
                                axis_quality.detach() > 0.5).to(axis_quality.dtype).mean()
                            probe_quality_target_gt_005 = (
                                quality_target.detach() > 0.05).to(quality_target.dtype).mean()
                            if self.use_geometry_quality_head and compacted_geometry_quality_preds is not None:
                                loss_axis_score_quality = self.loss_axis_score_quality(
                                    compacted_geometry_quality_preds, quality_target.detach(),
                                    weight=teacher_weight.detach())
                                loss_sat_geometry_quality = compacted_geometry_quality_preds.mean().detach()
                            elif self.axis_refine_align_centerness:
                                loss_axis_score_quality = self.loss_axis_score_quality(
                                    compacted_centerness_preds, quality_target.detach(),
                                    weight=teacher_weight.detach())
                                loss_sat_geometry_quality = compacted_centerness_preds.mean().detach()
                            loss_sat_axis_quality = axis_quality.mean().detach()
                            loss_sat_quality_target = quality_target.mean().detach()
                            loss_sat_refine_center = (
                                center_delta.detach() - target_center_delta.detach()).abs().mean()
                            loss_sat_refine_wh = (
                                log_wh_delta.detach() - target_log_wh_delta.detach()).abs().mean()
                        axis_factor = self._axis_residual_factor()
                        loss_symmetry_ss = loss_symmetry_ss + axis_factor * (
                            loss_axis_teacher + loss_axis_view +
                            loss_axis_distill + loss_axis_vote +
                            loss_axis_center + loss_axis_wh +
                            self.axis_base_iou_identity_weight *
                            loss_axis_base_iou_identity +
                            loss_axis_quality + loss_axis_score_quality +
                            self.axis_residual_consistency_weight *
                            loss_axis_residual_consistency +
                            self.axis_k1_segment_consistency_weight *
                            loss_axis_k1_segment_consistency +
                            self.axis_k1_boundary_consistency_weight *
                            loss_axis_k1_boundary_consistency +
                            self.axis_k1_quality_consistency_weight *
                            loss_axis_k1_quality_consistency +
                            self.axis_k2_ws_condition_weight *
                            loss_axis_k2_ws_condition +
                            self.axis_k3_short_axis_weight *
                            loss_axis_k3_short_axis +
                            self.axis_k7_decoupled_weight *
                            loss_axis_k7_decoupled +
                            self.axis_object_quality_loss_weight *
                            loss_axis_object_quality +
                            self.axis_fg_purity_loss_weight *
                            loss_axis_fg_purity +
                            self.axis_bd_reliability_loss_weight *
                            loss_axis_bd_reliability +
                            self.axis_region_slot_role_loss_weight * loss_region_slot_role +
                            self.axis_region_slot_quality_loss_weight * loss_region_slot_quality +
                            self.axis_slotsat_recall_loss_weight * loss_axis_slotsat_recall +
                            self.axis_candidate_quality_loss_weight * loss_axis_candidate_quality +
                            self.axis_candidate_rank_loss_weight * loss_axis_candidate_rank)
                        loss_sat_vote_std = axis_out['vote_std'].detach()
                        loss_sat_effective_votes = axis_out['effective_votes'].detach()
                        loss_sat_token_oob = axis_out['token_oob_ratio'].detach()
                        loss_sat_weight_entropy = axis_out['weight_entropy'].detach()
                        loss_sat_segment_top1 = segment_weights.detach().max(dim=-1).values.mean()
                        loss_sat_active_segments = axis_out['active_segments_mean'].detach()
                        loss_sat_active_ratio = (flat_active_segments > 0).to(axis_angles.dtype).mean().detach()
                        loss_sat_reliability = flat_geometry_reliability.mean().detach()
                        loss_sat_reliable_ratio = (flat_geometry_reliability > 0.5).to(axis_angles.dtype).mean().detach()
                        loss_sat_teacher_w = teacher_weight.mean().detach()
                        loss_sat_vote_w = vote_base_weight.mean().detach()
                        loss_sat_uncertainty_weight = uncertainty_weight.mean().detach()
                        loss_sat_slot_fg = axis_out.get('slot_fg_mean', loss_sat_slot_fg).detach()
                        loss_sat_slot_bd = axis_out.get('slot_bd_mean', loss_sat_slot_bd).detach()
                        loss_sat_slot_bg = axis_out.get('slot_bg_mean', loss_sat_slot_bg).detach()
                        loss_sat_slot_entropy = axis_out.get('slot_entropy', loss_sat_slot_entropy).detach()
                        loss_sat_slot_bg_dominance = axis_out.get(
                            'slot_bg_dominance', loss_sat_slot_bg_dominance).detach()
                        loss_sat_slot_residual_norm = axis_out.get(
                            'slot_residual_norm', loss_sat_slot_residual_norm).detach()
                        loss_object_slot_fg = axis_out.get(
                            'object_slot_fg_mean', loss_object_slot_fg).detach()
                        loss_object_slot_bd = axis_out.get(
                            'object_slot_bd_mean', loss_object_slot_bd).detach()
                        loss_object_slot_bg = axis_out.get(
                            'object_slot_bg_mean', loss_object_slot_bg).detach()
                        loss_object_slot_entropy = axis_out.get(
                            'object_slot_entropy', loss_object_slot_entropy).detach()
                        loss_object_slot_fg_bg_contrast = axis_out.get(
                            'object_slot_fg_bg_contrast', loss_object_slot_fg_bg_contrast).detach()
                        loss_object_slot_boundary_contrast = axis_out.get(
                            'object_slot_boundary_contrast', loss_object_slot_boundary_contrast).detach()
                        loss_object_slot_boundary_peakiness = axis_out.get(
                            'object_slot_boundary_peakiness', loss_object_slot_boundary_peakiness).detach()
                        loss_object_slot_axis_alignment = axis_out.get(
                            'object_slot_axis_alignment', loss_object_slot_axis_alignment).detach()
                        loss_object_slot_token_shift = axis_out.get(
                            'object_slot_token_shift', loss_object_slot_token_shift).detach()
                        loss_object_slot_quality = axis_out.get(
                            'object_slot_quality_mean', loss_object_slot_quality).detach()
                        loss_object_slot_fg_purity = axis_out.get(
                            'object_slot_fg_purity_mean', loss_object_slot_fg_purity).detach()
                        loss_object_slot_bd_reliability = axis_out.get(
                            'object_slot_bd_reliability_mean', loss_object_slot_bd_reliability).detach()
                        loss_object_slot_prior_adapt = axis_out.get(
                            'object_slot_prior_adapt', loss_object_slot_prior_adapt).detach()
                        loss_object_slot_purify_gate = axis_out.get(
                            'object_slot_purify_gate', loss_object_slot_purify_gate).detach()
                        loss_object_slot_purify_delta = axis_out.get(
                            'object_slot_purify_delta', loss_object_slot_purify_delta).detach()
                        loss_object_slot_center_fg = axis_out.get(
                            'object_slot_center_fg', loss_object_slot_center_fg).detach()
                        loss_object_slot_boundary_bd = axis_out.get(
                            'object_slot_boundary_bd', loss_object_slot_boundary_bd).detach()
                        loss_object_slot_endpoint_bg = axis_out.get(
                            'object_slot_endpoint_bg', loss_object_slot_endpoint_bg).detach()
                        loss_object_slot_fg_boundary_gap = axis_out.get(
                            'object_slot_fg_boundary_gap', loss_object_slot_fg_boundary_gap).detach()
                        loss_object_slot_bd_axis_gap = axis_out.get(
                            'object_slot_bd_axis_gap', loss_object_slot_bd_axis_gap).detach()
                        loss_object_slot_adaptive_gate = axis_out.get(
                            'object_slot_adaptive_gate', loss_object_slot_adaptive_gate).detach()
                        loss_object_slot_adaptive_delta = axis_out.get(
                            'object_slot_adaptive_delta', loss_object_slot_adaptive_delta).detach()
                        loss_region_slot_fg = axis_out.get(
                            'region_slot_fg_mean', loss_region_slot_fg).detach()
                        loss_region_slot_bd = axis_out.get(
                            'region_slot_bd_mean', loss_region_slot_bd).detach()
                        loss_region_slot_bg = axis_out.get(
                            'region_slot_bg_mean', loss_region_slot_bg).detach()
                        loss_region_slot_entropy = axis_out.get(
                            'region_slot_entropy', loss_region_slot_entropy).detach()
                        loss_region_slot_fg_bg_contrast = axis_out.get(
                            'region_slot_fg_bg_contrast', loss_region_slot_fg_bg_contrast).detach()
                        loss_region_slot_bd_bg_contrast = axis_out.get(
                            'region_slot_bd_bg_contrast', loss_region_slot_bd_bg_contrast).detach()
                        loss_region_slot_center_fg = axis_out.get(
                            'region_slot_center_fg', loss_region_slot_center_fg).detach()
                        loss_region_slot_boundary_bd = axis_out.get(
                            'region_slot_boundary_bd', loss_region_slot_boundary_bd).detach()
                        loss_region_slot_outer_bg = axis_out.get(
                            'region_slot_outer_bg', loss_region_slot_outer_bg).detach()
                        loss_region_slot_fg_inner_gap = axis_out.get(
                            'region_slot_fg_inner_gap', loss_region_slot_fg_inner_gap).detach()
                        loss_region_slot_bg_outer_gap = axis_out.get(
                            'region_slot_bg_outer_gap', loss_region_slot_bg_outer_gap).detach()
                        loss_region_slot_bd_ring_gap = axis_out.get(
                            'region_slot_bd_ring_gap', loss_region_slot_bd_ring_gap).detach()
                        loss_region_slot_role_separation = axis_out.get(
                            'region_slot_role_separation', loss_region_slot_role_separation).detach()
                        loss_region_slot_confidence = axis_out.get(
                            'region_slot_confidence', loss_region_slot_confidence).detach()
                        loss_region_slot_prior_adapt = axis_out.get(
                            'region_slot_prior_adapt', loss_region_slot_prior_adapt).detach()
                        loss_region_slot_token_shift = axis_out.get(
                            'region_slot_token_shift', loss_region_slot_token_shift).detach()
                        loss_region_slot_quality = axis_out.get(
                            'region_slot_quality_mean', loss_region_slot_quality).detach()
                        loss_region_slot_fg_purity = axis_out.get(
                            'region_slot_fg_purity_mean', loss_region_slot_fg_purity).detach()
                        loss_region_slot_bd_reliability = axis_out.get(
                            'region_slot_bd_reliability_mean', loss_region_slot_bd_reliability).detach()
                        loss_region_slot_oob = axis_out.get(
                            'region_slot_oob', loss_region_slot_oob).detach()
                        loss_region_slot_token_shift = axis_out.get(
                            'region_slot_token_shift', loss_region_slot_token_shift).detach()
                        loss_region_slot_raw_token_shift = axis_out.get(
                            'region_slot_raw_token_shift', loss_region_slot_raw_token_shift).detach()
                        loss_region_slot_role_loss_log = axis_out.get(
                            'region_slot_role_loss', loss_region_slot_role_loss_log).detach()
                        loss_region_slot_bidirectional_delta = axis_out.get(
                            'region_slot_bidirectional_delta', loss_region_slot_bidirectional_delta).detach()
                        loss_region_slot_boundary_delta = axis_out.get(
                            'region_slot_boundary_delta', loss_region_slot_boundary_delta).detach()
                        loss_region_slot_route_fg = axis_out.get(
                            'region_slot_route_fg', loss_region_slot_route_fg).detach()
                        loss_region_slot_route_bd = axis_out.get(
                            'region_slot_route_bd', loss_region_slot_route_bd).detach()
                        loss_region_slot_route_bg = axis_out.get(
                            'region_slot_route_bg', loss_region_slot_route_bg).detach()
                        loss_region_slot_route_gate = axis_out.get(
                            'region_slot_route_gate', loss_region_slot_route_gate).detach()
                        loss_region_slot_route_objectness = axis_out.get(
                            'region_slot_route_objectness', loss_region_slot_route_objectness).detach()
                        loss_region_slot_route_delta = axis_out.get(
                            'region_slot_route_delta', loss_region_slot_route_delta).detach()
                        loss_region_slot_assignment_gate = axis_out.get(
                            'region_slot_assignment_gate', loss_region_slot_assignment_gate).detach()
                        loss_region_slot_assignment_min = axis_out.get(
                            'region_slot_assignment_min', loss_region_slot_assignment_min).detach()
                        loss_region_slot_assignment_max = axis_out.get(
                            'region_slot_assignment_max', loss_region_slot_assignment_max).detach()
                        loss_region_slot_assignment_entropy = axis_out.get(
                            'region_slot_assignment_entropy', loss_region_slot_assignment_entropy).detach()
                        loss_region_slot_assignment_fg = axis_out.get(
                            'region_slot_assignment_fg', loss_region_slot_assignment_fg).detach()
                        loss_region_slot_assignment_bd = axis_out.get(
                            'region_slot_assignment_bd', loss_region_slot_assignment_bd).detach()
                        loss_region_slot_assignment_bg = axis_out.get(
                            'region_slot_assignment_bg', loss_region_slot_assignment_bg).detach()
                        loss_region_slot_assignment_residual_abs = axis_out.get(
                            'region_slot_assignment_residual_abs',
                            loss_region_slot_assignment_residual_abs).detach()
                        loss_region_slot_segment_assignment = axis_out.get(
                            'region_slot_segment_assignment_mean', loss_region_slot_segment_assignment).detach()
                        loss_region_slot_segment_assignment_min = axis_out.get(
                            'region_slot_segment_assignment_min', loss_region_slot_segment_assignment_min).detach()
                        loss_region_slot_segment_assignment_max = axis_out.get(
                            'region_slot_segment_assignment_max', loss_region_slot_segment_assignment_max).detach()
                        loss_region_slot_assignment_logit_bias_abs = axis_out.get(
                            'region_slot_assignment_logit_bias_abs',
                            loss_region_slot_assignment_logit_bias_abs).detach()
                        loss_token_router_axis = axis_out.get(
                            'token_router_axis', loss_token_router_axis).detach()
                        loss_token_router_boundary = axis_out.get(
                            'token_router_boundary', loss_token_router_boundary).detach()
                        loss_token_router_context = axis_out.get(
                            'token_router_context', loss_token_router_context).detach()
                        loss_boundary_contrast_delta = axis_out.get(
                            'boundary_contrast_delta', loss_boundary_contrast_delta).detach()
                        loss_reliability_gate_mean = axis_out.get(
                            'reliability_gate_mean', loss_reliability_gate_mean).detach()
                        loss_reliability_gate_min = axis_out.get(
                            'reliability_gate_min', loss_reliability_gate_min).detach()
                        loss_reliability_gate_max = axis_out.get(
                            'reliability_gate_max', loss_reliability_gate_max).detach()
                        loss_reliability_gate_raw = axis_out.get(
                            'reliability_gate_raw', loss_reliability_gate_raw).detach()
                        loss_reliability_gate_entropy = axis_out.get(
                            'reliability_gate_entropy', loss_reliability_gate_entropy).detach()
                        if 'segment_gates' in axis_out:
                            seg_gates = axis_out['segment_gates'].detach()
                            loss_sat_gate_mean = seg_gates.mean()
                            gate_prob = seg_gates.clamp(min=1e-6, max=1 - 1e-6)
                            loss_sat_gate_entropy = (-(
                                gate_prob * gate_prob.log() +
                                (1 - gate_prob) * (1 - gate_prob).log())).mean()
                else:
                    quality_mask = compacted_ar_quality_targets.min(dim=1).values >= self.ar_quality_thr
                    if quality_mask.any():
                        d_ang_ar = d_ang_ar[quality_mask]
                        loss_symmetry_ss = self.loss_ar_ss(
                            d_ang_ar,
                            torch.zeros_like(d_ang_ar))
                    else:
                        loss_symmetry_ss = d_ang_ar.sum() * 0
                if self.ar_keep_original_symmetry:
                    compacted_agnostic_mask = None
                    if self.rotation_agnostic_classes:
                        compacted_labels = torch.empty(
                            bid.shape, dtype=pos_labels.dtype,
                            device=bid.device).index_reduce_(
                                0, idx, pos_labels, 'mean',
                                include_self=False)[bmsk].view(-1, 3)[:, 0]
                        compacted_agnostic_mask = self._get_rotation_agnostic_mask(
                            compacted_labels)
                    loss_original_symmetry_ss = self.loss_symmetry_ss(
                        compacted_angle_preds[:, 0], compacted_angle_preds[:, 1],
                        compacted_angle_preds[:, 2], compacted_angle_targets[:, 0],
                        compacted_angle_targets[:, 1], compacted_agnostic_mask)
                    loss_symmetry_ss = (
                        loss_original_symmetry_ss +
                        self.ar_aux_loss_weight * loss_symmetry_ss)
            else:
                compacted_agnostic_mask = None
                if self.rotation_agnostic_classes:
                    compacted_labels = torch.empty(
                        bid.shape, dtype=pos_labels.dtype,
                        device=bid.device).index_reduce_(
                            0, idx, pos_labels, 'mean',
                            include_self=False)[bmsk].view(-1, 3)[:, 0]
                    compacted_agnostic_mask = self._get_rotation_agnostic_mask(
                        compacted_labels)

                loss_symmetry_ss = self.loss_symmetry_ss(
                    compacted_angle_preds[:, 0], compacted_angle_preds[:, 1],
                    compacted_angle_preds[:, 2], compacted_angle_targets[:, 0],
                    compacted_angle_targets[:, 1], compacted_agnostic_mask)

            if self.use_reweighted_loss_bbox:
                loss_bbox = math.exp(-loss_symmetry_ss.item()) * loss_bbox

        else:
            loss_bbox = pos_bbox_preds.sum()
            loss_centerness = pos_centerness.sum()
            loss_symmetry_ss = pos_angle_preds.sum()

        return dict(
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            loss_centerness=loss_centerness,
            loss_symmetry_ss=loss_symmetry_ss,
            loss_r8_objectness=loss_r8_objectness,
            loss_axis_recall_objectness=loss_axis_recall_objectness,
            axis_recall_obj_pos=loss_axis_recall_objectness_pos,
            axis_recall_obj_neg=loss_axis_recall_objectness_neg,
            axis_recall_obj_gap=loss_axis_recall_objectness_gap,
            axis_recall_obj_target=loss_axis_recall_objectness_target,
            loss_axis_candidate_quality=loss_axis_candidate_quality,
            loss_axis_candidate_rank=loss_axis_candidate_rank,
            axis_candidate_quality_pred=loss_axis_candidate_quality_pred,
            axis_candidate_quality_target=loss_axis_candidate_quality_target,
            axis_candidate_quality_corr=loss_axis_candidate_quality_corr,
            axis_candidate_quality_pair_frac=loss_axis_candidate_quality_pair_frac,
            loss_axis_slotsat_recall=loss_axis_slotsat_recall,
            axis_slotsat_recall_pred=loss_axis_slotsat_recall_pred,
            axis_slotsat_recall_target=loss_axis_slotsat_recall_target,
            axis_slotsat_recall_corr=loss_axis_slotsat_recall_corr,
            sat_vote_std=loss_sat_vote_std,
            sat_effective_votes=loss_sat_effective_votes,
            sat_token_oob=loss_sat_token_oob,
            sat_weight_entropy=loss_sat_weight_entropy,
            sat_active_segments=loss_sat_active_segments,
            sat_active_ratio=loss_sat_active_ratio,
            sat_reliability=loss_sat_reliability,
            sat_reliable_ratio=loss_sat_reliable_ratio,
            sat_teacher_w=loss_sat_teacher_w,
            sat_vote_w=loss_sat_vote_w,
            sat_axis_quality=loss_sat_axis_quality,
            sat_quality_target=loss_sat_quality_target,
            sat_refine_center=loss_sat_refine_center,
            sat_refine_wh=loss_sat_refine_wh,
            sat_gate_mean=loss_sat_gate_mean,
            sat_gate_entropy=loss_sat_gate_entropy,
            sat_geometry_quality=loss_sat_geometry_quality,
            sat_cls_quality_weight=loss_sat_cls_quality_weight,
            sat_cls_quality_target=loss_sat_cls_quality_target,
            r8_objectness_pos=loss_r8_objectness_pos,
            r8_objectness_neg=loss_r8_objectness_neg,
            r8_objectness_gap=loss_r8_objectness_gap,
            r8_objectness_target=loss_r8_objectness_target,
            sat_geo_pos_weight=loss_sat_geo_pos_weight,
            sat_geo_pos_target=loss_sat_geo_pos_target,
            sat_uncertainty_weight=loss_sat_uncertainty_weight,
            sat_boundary=loss_sat_boundary,
            sat_boundary_center=loss_sat_boundary_center,
            sat_boundary_minor=loss_sat_boundary_minor,
            sat_boundary_disagreement=loss_sat_boundary_disagreement,
            sat_segment_top1=loss_sat_segment_top1,
            sat_refine_lambda=loss_sat_refine_lambda,
            sat_base_iou_protect=loss_sat_base_iou_protect,
            sat_base_iou=loss_sat_base_iou,
            sat_refined_iou=loss_sat_refined_iou,
            sat_delta_iou=loss_sat_delta_iou,
            sat_refine_improve=loss_sat_refine_improve,
            sat_refine_hurt=loss_sat_refine_hurt,
            sat_head_distill=loss_sat_head_distill,
            sat_head_distill_weight=loss_sat_head_distill_weight,
            sat_residual_consistency=loss_sat_residual_consistency,
            sat_k1_segment_consistency=loss_sat_k1_segment_consistency,
            sat_k1_boundary_consistency=loss_sat_k1_boundary_consistency,
            sat_k1_quality_consistency=loss_sat_k1_quality_consistency,
            sat_k2_ws_condition=loss_sat_k2_ws_condition,
            sat_k2_center=loss_sat_k2_center,
            sat_k2_wh=loss_sat_k2_wh,
            sat_k2_angle=loss_sat_k2_angle,
            sat_k2_weight=loss_sat_k2_weight,
            sat_k3_short_axis=loss_sat_k3_short_axis,
            sat_k3_minor_center=loss_sat_k3_minor_center,
            sat_k3_minor_wh=loss_sat_k3_minor_wh,
            sat_k3_weight=loss_sat_k3_weight,
            sat_k5_boundary_quality=loss_sat_k5_boundary_quality,
            sat_k5_boundary_uncertainty=loss_sat_k5_boundary_uncertainty,
            sat_k6_geom_weight=loss_sat_k6_geom_weight,
            sat_k7_decoupled=loss_sat_k7_decoupled,
            sat_k7_major=loss_sat_k7_major,
            sat_k7_minor=loss_sat_k7_minor,
            sat_slot_fg=loss_sat_slot_fg,
            sat_slot_bd=loss_sat_slot_bd,
            sat_slot_bg=loss_sat_slot_bg,
            sat_slot_entropy=loss_sat_slot_entropy,
            sat_slot_bg_dominance=loss_sat_slot_bg_dominance,
            sat_slot_residual_norm=loss_sat_slot_residual_norm,
            object_slot_fg=loss_object_slot_fg,
            object_slot_bd=loss_object_slot_bd,
            object_slot_bg=loss_object_slot_bg,
            object_slot_entropy=loss_object_slot_entropy,
            object_slot_fg_bg_contrast=loss_object_slot_fg_bg_contrast,
            object_slot_boundary_contrast=loss_object_slot_boundary_contrast,
            object_slot_boundary_peakiness=loss_object_slot_boundary_peakiness,
            object_slot_axis_alignment=loss_object_slot_axis_alignment,
            object_slot_token_shift=loss_object_slot_token_shift,
            object_slot_quality=loss_object_slot_quality,
            object_slot_fg_purity=loss_object_slot_fg_purity,
            object_slot_bd_reliability=loss_object_slot_bd_reliability,
            object_slot_prior_adapt=loss_object_slot_prior_adapt,
            object_slot_purify_gate=loss_object_slot_purify_gate,
            object_slot_purify_delta=loss_object_slot_purify_delta,
            object_slot_center_fg=loss_object_slot_center_fg,
            object_slot_boundary_bd=loss_object_slot_boundary_bd,
            object_slot_endpoint_bg=loss_object_slot_endpoint_bg,
            object_slot_fg_boundary_gap=loss_object_slot_fg_boundary_gap,
            object_slot_bd_axis_gap=loss_object_slot_bd_axis_gap,
            object_slot_adaptive_gate=loss_object_slot_adaptive_gate,
            object_slot_adaptive_delta=loss_object_slot_adaptive_delta,
            region_slot_fg=loss_region_slot_fg,
            region_slot_bd=loss_region_slot_bd,
            region_slot_bg=loss_region_slot_bg,
            region_slot_entropy=loss_region_slot_entropy,
            region_slot_fg_bg_contrast=loss_region_slot_fg_bg_contrast,
            region_slot_bd_bg_contrast=loss_region_slot_bd_bg_contrast,
            region_slot_center_fg=loss_region_slot_center_fg,
            region_slot_boundary_bd=loss_region_slot_boundary_bd,
            region_slot_outer_bg=loss_region_slot_outer_bg,
            region_slot_fg_inner_gap=loss_region_slot_fg_inner_gap,
            region_slot_bg_outer_gap=loss_region_slot_bg_outer_gap,
            region_slot_bd_ring_gap=loss_region_slot_bd_ring_gap,
            region_slot_role_separation=loss_region_slot_role_separation,
            region_slot_confidence=loss_region_slot_confidence,
            region_slot_prior_adapt=loss_region_slot_prior_adapt,
            region_slot_token_shift=loss_region_slot_token_shift,
            region_slot_quality=loss_region_slot_quality,
            region_slot_fg_purity=loss_region_slot_fg_purity,
            region_slot_bd_reliability=loss_region_slot_bd_reliability,
            region_slot_oob=loss_region_slot_oob,
            region_slot_raw_token_shift=loss_region_slot_raw_token_shift,
            region_slot_role_loss=loss_region_slot_role_loss_log,
            region_slot_quality_loss=loss_region_slot_quality.detach(),
            region_slot_quality_target=loss_region_slot_quality_target.detach(),
            region_slot_bidirectional_delta=loss_region_slot_bidirectional_delta,
            region_slot_boundary_delta=loss_region_slot_boundary_delta,
            region_slot_route_fg=loss_region_slot_route_fg,
            region_slot_route_bd=loss_region_slot_route_bd,
            region_slot_route_bg=loss_region_slot_route_bg,
            region_slot_route_gate=loss_region_slot_route_gate,
            region_slot_route_objectness=loss_region_slot_route_objectness,
            region_slot_route_delta=loss_region_slot_route_delta,
            region_slot_assignment_gate=loss_region_slot_assignment_gate,
            region_slot_assignment_min=loss_region_slot_assignment_min,
            region_slot_assignment_max=loss_region_slot_assignment_max,
            region_slot_assignment_entropy=loss_region_slot_assignment_entropy,
            region_slot_assignment_fg=loss_region_slot_assignment_fg,
            region_slot_assignment_bd=loss_region_slot_assignment_bd,
            region_slot_assignment_bg=loss_region_slot_assignment_bg,
            region_slot_assignment_residual_abs=loss_region_slot_assignment_residual_abs,
            region_slot_segment_assignment=loss_region_slot_segment_assignment,
            region_slot_segment_assignment_min=loss_region_slot_segment_assignment_min,
            region_slot_segment_assignment_max=loss_region_slot_segment_assignment_max,
            region_slot_assignment_logit_bias_abs=loss_region_slot_assignment_logit_bias_abs,
            token_router_axis=loss_token_router_axis,
            token_router_boundary=loss_token_router_boundary,
            token_router_context=loss_token_router_context,
            boundary_contrast_delta=loss_boundary_contrast_delta,
            reliability_gate_mean=loss_reliability_gate_mean,
            reliability_gate_min=loss_reliability_gate_min,
            reliability_gate_max=loss_reliability_gate_max,
            reliability_gate_raw=loss_reliability_gate_raw,
            reliability_gate_entropy=loss_reliability_gate_entropy,
            object_quality_target=loss_object_quality_target,
            fg_purity_target=loss_fg_purity_target,
            bd_reliability_target=loss_bd_reliability_target,
            loss_axis_object_quality=loss_axis_object_quality.detach(),
            loss_axis_fg_purity=loss_axis_fg_purity.detach(),
            loss_axis_bd_reliability=loss_axis_bd_reliability.detach(),
            pure_slot_fg=loss_pure_slot_fg,
            pure_slot_bd=loss_pure_slot_bd,
            pure_slot_bg=loss_pure_slot_bg,
            pure_slot_entropy=loss_pure_slot_entropy,
            pure_slot_gate=loss_pure_slot_gate,
            pure_slot_aspect_gate=loss_pure_slot_aspect_gate,
            pure_slot_factor=loss_pure_slot_factor,
            pure_slot_delta=loss_pure_slot_delta,
            pure_slot_role_cls_delta=loss_pure_slot_role_cls_delta,
            pure_slot_role_ctr_delta=loss_pure_slot_role_ctr_delta,
            pure_slot_role_cls_logit_delta=loss_pure_slot_role_cls_logit_delta,
            pure_slot_role_ctr_logit_delta=loss_pure_slot_role_ctr_logit_delta,
            pure_slot_prior=loss_pure_slot_prior,
            pure_slot_fg_bg_contrast=loss_pure_slot_fg_bg_contrast,
            pure_slot_bd_bg_contrast=loss_pure_slot_bd_bg_contrast,
            loss_pure_slot_cls_aux=loss_pure_slot_cls_aux,
            pure_slot_cls_aux_pos=loss_pure_slot_cls_aux_pos,
            pure_slot_cls_aux_neg=loss_pure_slot_cls_aux_neg,
            pure_slot_cls_aux_gap=loss_pure_slot_cls_aux_gap,
            loss_pure_slot_ctr_aux=loss_pure_slot_ctr_aux,
            pure_slot_ctr_aux_pos=loss_pure_slot_ctr_aux_pos,
            pure_slot_ctr_aux_neg=loss_pure_slot_ctr_aux_neg,
            pure_slot_ctr_aux_gap=loss_pure_slot_ctr_aux_gap,
            pure_slot_ctr_aux_target=loss_pure_slot_ctr_aux_target,
            loss_pure_slot_aux=loss_pure_slot_aux,
            pure_slot_role_balance_loss=loss_pure_slot_role_balance,
            probe_ar_factor=probe_ar_factor,
            probe_axis_factor=probe_axis_factor,
            probe_axis_adapter_factor=probe_axis_adapter_factor,
            probe_pure_slot_factor=probe_pure_slot_factor,
            probe_num_pos=probe_num_pos,
            probe_num_axis_samples=probe_num_axis_samples,
            probe_geom_rel_min=probe_geom_rel_min,
            probe_geom_rel_max=probe_geom_rel_max,
            probe_active_seg_min=probe_active_seg_min,
            probe_active_seg_max=probe_active_seg_max,
            probe_axis_quality_gt_05=probe_axis_quality_gt_05,
            probe_quality_target_gt_005=probe_quality_target_gt_005,
            probe_refined_iou_valid=probe_refined_iou_valid,
            probe_refine_improve_minus_hurt=probe_refine_improve_minus_hurt,
            probe_object_quality_blend=probe_object_quality_blend,
            probe_region_quality_blend=probe_region_quality_blend,
            probe_base_geom_rel_mean=probe_base_geom_rel_mean,
            probe_slot_rel_mean=probe_slot_rel_mean,
            probe_slot_rel_blend=probe_slot_rel_blend,
            m2_z_mean=loss_m2_z_mean,
            m2_z_std=loss_m2_z_std,
            m2_delta_mean=loss_m2_delta_mean,
            m2_delta_std=loss_m2_delta_std,
            m2_delta_l2=loss_m2_delta_l2,
            m2_gamma=loss_m2_gamma,
            m2_delta_ratio=loss_m2_delta_ratio,
            m2_grid_oob=loss_m2_grid_oob,
            m2_boundary_entropy=loss_m2_boundary_entropy,
            m2_boundary_width=loss_m2_boundary_width,
            m2_boundary_oob=loss_m2_boundary_oob,
            m2_weak_boundary_kl=loss_m2_weak_boundary_kl,
            m2_weak_boundary_peak=loss_m2_weak_boundary_peak,
            loss_m2_weak_boundary=loss_m2_weak_boundary)

    def get_targets(
        self, points: List[Tensor], batch_gt_instances: InstanceList
    ) -> Tuple[List[Tensor], List[Tensor], List[Tensor]]:
        """Compute regression, classification and centerness targets for points
        in multiple images.
        Args:
            points (list[Tensor]): Points of each fpn level, each has shape
                (num_points, 2).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance.  It usually includes ``bboxes`` and ``labels``
                attributes.
        Returns:
            tuple: Targets of each level.
            - concat_lvl_labels (list[Tensor]): Labels of each level.
            - concat_lvl_bbox_targets (list[Tensor]): BBox targets of each \
                level.
            - concat_lvl_angle_targets (list[Tensor]): Angle targets of \
                each level.
        """
        assert len(points) == len(self.regress_ranges)
        num_levels = len(points)
        # expand regress ranges to align with points
        expanded_regress_ranges = [
            points[i].new_tensor(self.regress_ranges[i])[None].expand_as(
                points[i]) for i in range(num_levels)
        ]
        # concat all levels points and regress ranges
        concat_regress_ranges = torch.cat(expanded_regress_ranges, dim=0)
        concat_points = torch.cat(points, dim=0)

        # the number of points per img, per lvl
        num_points = [center.size(0) for center in points]

        # get labels and bbox_targets of each image
        labels_list, bbox_targets_list, \
            angle_targets_list, ar_angle_targets_list, ar_quality_targets_list, \
            ar_aux_angle_targets_list, ar_aux_quality_targets_list, id_targets_list = multi_apply(
                self._get_targets_single,
                batch_gt_instances,
                points=concat_points,
                regress_ranges=concat_regress_ranges,
                num_points_per_lvl=num_points)

        # split to per img, per level
        labels_list = [labels.split(num_points, 0) for labels in labels_list]
        bbox_targets_list = [
            bbox_targets.split(num_points, 0)
            for bbox_targets in bbox_targets_list
        ]
        angle_targets_list = [
            angle_targets.split(num_points, 0)
            for angle_targets in angle_targets_list
        ]
        ar_angle_targets_list = [
            ar_angle_targets.split(num_points, 0)
            for ar_angle_targets in ar_angle_targets_list
        ]
        ar_quality_targets_list = [
            ar_quality_targets.split(num_points, 0)
            for ar_quality_targets in ar_quality_targets_list
        ]
        ar_aux_angle_targets_list = [
            ar_aux_angle_targets.split(num_points, 0)
            for ar_aux_angle_targets in ar_aux_angle_targets_list
        ]
        ar_aux_quality_targets_list = [
            ar_aux_quality_targets.split(num_points, 0)
            for ar_aux_quality_targets in ar_aux_quality_targets_list
        ]
        id_targets_list = [
            id_targets.split(num_points, 0) for id_targets in id_targets_list
        ]

        # concat per level image
        concat_lvl_labels = []
        concat_lvl_bbox_targets = []
        concat_lvl_angle_targets = []
        concat_lvl_ar_angle_targets = []
        concat_lvl_ar_quality_targets = []
        concat_lvl_ar_aux_angle_targets = []
        concat_lvl_ar_aux_quality_targets = []
        concat_lvl_id_targets = []
        for i in range(num_levels):
            concat_lvl_labels.append(
                torch.cat([labels[i] for labels in labels_list]))
            bbox_targets = torch.cat(
                [bbox_targets[i] for bbox_targets in bbox_targets_list])
            angle_targets = torch.cat(
                [angle_targets[i] for angle_targets in angle_targets_list])
            ar_angle_targets = torch.cat([
                ar_angle_targets[i]
                for ar_angle_targets in ar_angle_targets_list
            ])
            ar_quality_targets = torch.cat([
                ar_quality_targets[i]
                for ar_quality_targets in ar_quality_targets_list
            ])
            ar_aux_angle_targets = torch.cat([
                ar_aux_angle_targets[i]
                for ar_aux_angle_targets in ar_aux_angle_targets_list
            ])
            ar_aux_quality_targets = torch.cat([
                ar_aux_quality_targets[i]
                for ar_aux_quality_targets in ar_aux_quality_targets_list
            ])
            id_targets = torch.cat(
                [id_targets[i] for id_targets in id_targets_list])
            if self.norm_on_bbox:
                bbox_targets = bbox_targets / self.strides[i]
            concat_lvl_bbox_targets.append(bbox_targets)
            concat_lvl_angle_targets.append(angle_targets)
            concat_lvl_ar_angle_targets.append(ar_angle_targets)
            concat_lvl_ar_quality_targets.append(ar_quality_targets)
            concat_lvl_ar_aux_angle_targets.append(ar_aux_angle_targets)
            concat_lvl_ar_aux_quality_targets.append(ar_aux_quality_targets)
            concat_lvl_id_targets.append(id_targets)
        return (concat_lvl_labels, concat_lvl_bbox_targets,
                concat_lvl_angle_targets, concat_lvl_ar_angle_targets,
                concat_lvl_ar_quality_targets,
                concat_lvl_ar_aux_angle_targets,
                concat_lvl_ar_aux_quality_targets,
                concat_lvl_id_targets)

    def _get_targets_single(
            self, gt_instances: InstanceData, points: Tensor,
            regress_ranges: Tensor,
            num_points_per_lvl: List[int]) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute regression and classification targets for a single image."""
        num_points = points.size(0)
        num_gts = len(gt_instances)
        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels
        gt_bid = gt_instances.bid
        gt_ar_angles = getattr(gt_instances, 'ar_angles', None)
        gt_ar_qualities = getattr(gt_instances, 'ar_qualities', None)
        gt_ar_aux_angles = getattr(gt_instances, 'ar_aux_angles', None)
        gt_ar_aux_qualities = getattr(gt_instances, 'ar_aux_qualities', None)

        if num_gts == 0:
            return gt_labels.new_full((num_points,), self.num_classes), \
                   gt_bboxes.new_zeros((num_points, 4)), \
                   gt_bboxes.new_zeros((num_points, 1)), \
                   gt_bboxes.new_zeros((num_points, 1)), \
                   gt_bboxes.new_zeros((num_points, 1)), \
                   gt_bboxes.new_zeros((num_points, 1)), \
                   gt_bboxes.new_zeros((num_points, 1)), \
                   gt_bboxes.new_zeros((num_points,))

        areas = gt_bboxes.areas
        gt_bboxes = gt_bboxes.regularize_boxes(self.angle_version)

        # TODO: figure out why these two are different
        # areas = areas[None].expand(num_points, num_gts)
        areas = areas[None].repeat(num_points, 1)
        regress_ranges = regress_ranges[:, None, :].expand(
            num_points, num_gts, 2)
        points = points[:, None, :].expand(num_points, num_gts, 2)
        gt_bboxes = gt_bboxes[None].expand(num_points, num_gts, 5)
        gt_ctr, gt_wh, gt_angle = torch.split(gt_bboxes, [2, 2, 1], dim=2)

        cos_angle, sin_angle = torch.cos(gt_angle), torch.sin(gt_angle)
        rot_matrix = torch.cat([cos_angle, sin_angle, -sin_angle, cos_angle],
                               dim=-1).reshape(num_points, num_gts, 2, 2)
        offset = points - gt_ctr
        offset = torch.matmul(rot_matrix, offset[..., None])
        offset = offset.squeeze(-1)

        w, h = gt_wh[..., 0], gt_wh[..., 1]
        offset_x, offset_y = offset[..., 0], offset[..., 1]
        left = w / 2 + offset_x
        right = w / 2 - offset_x
        top = h / 2 + offset_y
        bottom = h / 2 - offset_y
        bbox_targets = torch.stack((left, top, right, bottom), -1)

        # condition1: inside a gt bbox
        inside_gt_bbox_mask = bbox_targets.min(-1)[0] > 0
        if self.center_sampling:
            # condition1: inside a `center bbox`
            radius = self.center_sample_radius
            stride = offset.new_zeros(offset.shape)

            # project the points on current lvl back to the `original` sizes
            lvl_begin = 0
            for lvl_idx, num_points_lvl in enumerate(num_points_per_lvl):
                lvl_end = lvl_begin + num_points_lvl
                stride[lvl_begin:lvl_end] = self.strides[lvl_idx] * radius
                lvl_begin = lvl_end

            inside_center_bbox_mask = (abs(offset) < stride).all(dim=-1)
            inside_gt_bbox_mask = torch.logical_and(inside_center_bbox_mask,
                                                    inside_gt_bbox_mask)

        # condition2: limit the regression range for each location
        max_regress_distance = bbox_targets.max(-1)[0]
        inside_regress_range = (
            (max_regress_distance >= regress_ranges[..., 0]) &
            (max_regress_distance <= regress_ranges[..., 1]))

        # if there are still more than one objects for a location,
        # we choose the one with minimal area
        areas[inside_gt_bbox_mask == 0] = INF
        areas[inside_regress_range == 0] = INF
        min_area, min_area_inds = areas.min(dim=1)

        # min_area_inds is between 0 and num_gt, for each point
        labels = gt_labels[min_area_inds]
        labels[min_area == INF] = self.num_classes  # set as BG
        bbox_targets = bbox_targets[range(num_points), min_area_inds]
        angle_targets = gt_angle[range(num_points), min_area_inds]
        if gt_ar_angles is None:
            ar_angle_targets = angle_targets
        else:
            ar_angle_targets = gt_ar_angles[min_area_inds].reshape(-1, 1)
        if gt_ar_qualities is None:
            ar_quality_targets = gt_bboxes.new_zeros((num_points, 1))
        else:
            ar_quality_targets = gt_ar_qualities[min_area_inds].reshape(-1, 1)
        if gt_ar_aux_angles is None:
            ar_aux_angle_targets = angle_targets
        else:
            ar_aux_angle_targets = gt_ar_aux_angles[min_area_inds].reshape(-1, 1)
        if gt_ar_aux_qualities is None:
            ar_aux_quality_targets = gt_bboxes.new_zeros((num_points, 1))
        else:
            ar_aux_quality_targets = gt_ar_aux_qualities[min_area_inds].reshape(-1, 1)
        bid_targets = gt_bid[min_area_inds]

        return (labels, bbox_targets, angle_targets,
                ar_angle_targets, ar_quality_targets,
                ar_aux_angle_targets, ar_aux_quality_targets,
                bid_targets)

    def _predict_by_feat_single(self,
                                cls_score_list: List[Tensor],
                                bbox_pred_list: List[Tensor],
                                angle_pred_list: List[Tensor],
                                score_factor_list: List[Tensor],
                                mlvl_priors: List[Tensor],
                                img_meta: dict,
                                cfg: ConfigDict,
                                rescale: bool = False,
                                with_nms: bool = True) -> InstanceData:
        """Transform a single image's features extracted from the head into
        bbox results.
        Args:
            cls_score_list (list[Tensor]): Box scores from all scale
                levels of a single image, each item has shape
                (num_priors * num_classes, H, W).
            bbox_pred_list (list[Tensor]): Box energies / deltas from
                all scale levels of a single image, each item has shape
                (num_priors * 4, H, W).
            angle_pred_list (list[Tensor]): Box angle for a single scale
                level with shape (N, num_points * encode_size, H, W).
            score_factor_list (list[Tensor]): Score factor from all scale
                levels of a single image, each item has shape
                (num_priors * 1, H, W).
            mlvl_priors (list[Tensor]): Each element in the list is
                the priors of a single level in feature pyramid. In all
                anchor-based methods, it has shape (num_priors, 4). In
                all anchor-free methods, it has shape (num_priors, 2)
                when `with_stride=True`, otherwise it still has shape
                (num_priors, 4).
            img_meta (dict): Image meta info.
            cfg (mmengine.Config): Test / postprocessing configuration,
                if None, test_cfg would be used.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.
            with_nms (bool): If True, do nms before return boxes.
                Defaults to True.
        Returns:
            :obj:`InstanceData`: Detection results of each image
            after the post process.
            Each item usually contains following keys.
                - scores (Tensor): Classification scores, has a shape
                  (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 5),
                  the last dimension 5 arrange as (x, y, w, h, t).
        """
        if score_factor_list[0] is None:
            # e.g. Retina, FreeAnchor, etc.
            with_score_factors = False
        else:
            # e.g. FCOS, PAA, ATSS, etc.
            with_score_factors = True

        cfg = self.test_cfg if cfg is None else cfg
        cfg = copy.deepcopy(cfg)
        img_shape = img_meta['img_shape']
        nms_pre = cfg.get('nms_pre', -1)

        mlvl_bbox_preds = []
        mlvl_valid_priors = []
        mlvl_scores = []
        mlvl_labels = []
        if with_score_factors:
            mlvl_score_factors = []
        else:
            mlvl_score_factors = None
        for level_idx, (
                cls_score, bbox_pred, angle_pred, score_factor, priors) in \
                enumerate(zip(cls_score_list, bbox_pred_list, angle_pred_list,
                              score_factor_list, mlvl_priors)):

            assert cls_score.size()[-2:] == bbox_pred.size()[-2:]

            bbox_pred = bbox_pred.permute(1, 2, 0).reshape(-1, 4)
            angle_pred = angle_pred.permute(1, 2, 0).reshape(
                -1, self.angle_coder.encode_size)
            if with_score_factors:
                score_factor = score_factor.permute(1, 2,
                                                    0).reshape(-1).sigmoid()
            candidate_quality_factor = None
            if (self.use_axis_candidate_quality and
                    self._cached_axis_candidate_quality_preds is not None and
                    level_idx < len(self._cached_axis_candidate_quality_preds)):
                candidate_quality = self._cached_axis_candidate_quality_preds[level_idx]
                if candidate_quality.dim() == 4:
                    candidate_quality = candidate_quality[0]
                candidate_quality_factor = candidate_quality.permute(1, 2, 0).reshape(-1).sigmoid()
            cls_score = cls_score.permute(1, 2,
                                          0).reshape(-1, self.cls_out_channels)
            if self.use_sigmoid_cls:
                scores = cls_score.sigmoid()
            else:
                # remind that we set FG labels to [0, num_class-1]
                # since mmdet v2.0
                # BG cat_id: num_class
                scores = cls_score.softmax(-1)[:, :-1]

            # After https://github.com/open-mmlab/mmdetection/pull/6268/,
            # this operation keeps fewer bboxes under the same `nms_pre`.
            # There is no difference in performance for most models. If you
            # find a slight drop in performance, you can set a larger
            # `nms_pre` than before.
            score_thr = cfg.get('score_thr', 0)

            results = filter_scores_and_topk(
                scores, score_thr, nms_pre,
                dict(
                    bbox_pred=bbox_pred, angle_pred=angle_pred, priors=priors))
            scores, labels, keep_idxs, filtered_results = results

            bbox_pred = filtered_results['bbox_pred']
            angle_pred = filtered_results['angle_pred']
            priors = filtered_results['priors']
            if candidate_quality_factor is not None:
                candidate_quality_factor = candidate_quality_factor[keep_idxs]

            decoded_angle = self.angle_coder.decode(angle_pred, keepdim=True)
            bbox_pred = torch.cat([bbox_pred, decoded_angle], dim=-1)

            if with_score_factors:
                score_factor = score_factor[keep_idxs]

            if (self.axis_candidate_quality_direct_score and
                    candidate_quality_factor is not None and
                    self.axis_candidate_quality_score_gamma > 0):
                cq = candidate_quality_factor.detach().clamp(0, 1).to(dtype=scores.dtype)
                cq_factor = 1.0 + self.axis_candidate_quality_score_gamma * (
                    cq - self.axis_candidate_quality_center)
                cq_factor = cq_factor.clamp(
                    min=self.axis_candidate_quality_min_factor,
                    max=self.axis_candidate_quality_max_factor)
                if with_score_factors:
                    score_factor = score_factor * cq_factor
                else:
                    scores = scores * cq_factor

            if self.axis_inference_refine and self.axis_token_transformer is not None:
                base_bboxes = self.bbox_coder.decode(priors, bbox_pred, max_shape=img_shape)
                level_ids = priors.new_full((base_bboxes.size(0),), level_idx, dtype=torch.long)
                # DOTA test/dump uses batch size 1 in our scripts; this keeps the
                # path robust for the selected image tensors passed by MMDet.
                batch_inds = priors.new_zeros((base_bboxes.size(0),), dtype=torch.long)
                score_prior = scores
                if with_score_factors:
                    score_prior = score_prior * score_factor
                need_joint_quality = (
                    self.axis_joint_quality_score_fusion and
                    self.use_axis_slotsat_recall_scorer)
                refine_selection_mask = None
                refine_inds = None
                refine_topk = int(self.axis_inference_refine_topk)
                if refine_topk > 0 and base_bboxes.size(0) > refine_topk:
                    score_for_select = score_prior.detach().reshape(-1)
                    select_wh = base_bboxes[:, 2:4].abs().clamp(min=1.0)
                    select_aspect = (
                        select_wh.max(dim=-1).values /
                        select_wh.min(dim=-1).values.clamp(min=1.0))
                    score_low = min(max(self.axis_inference_refine_score_low, 0.0), 1.0)
                    score_high = min(max(self.axis_inference_refine_score_high, score_low), 1.0)
                    min_aspect = max(self.axis_inference_refine_min_aspect, 1.0)
                    eligible = (
                        (score_for_select >= score_low) &
                        (score_for_select <= score_high) &
                        (select_aspect >= min_aspect))
                    aspect_bonus = torch.tanh(torch.log(select_aspect.clamp(min=1.0)))
                    priority = aspect_bonus
                    if score_high > score_low:
                        low_score_bonus = (
                            (score_high - score_for_select) /
                            max(score_high - score_low, 1e-6)).clamp(0, 1)
                        priority = priority + low_score_bonus
                    if eligible.any():
                        priority = priority.masked_fill(~eligible, -1e6)
                    else:
                        priority = priority + score_for_select
                    refine_inds = priority.topk(refine_topk).indices
                    refine_selection_mask = torch.zeros(
                        base_bboxes.size(0), dtype=torch.bool, device=base_bboxes.device)
                    refine_selection_mask[refine_inds] = True

                use_joint_quality = need_joint_quality and refine_inds is None
                if use_joint_quality:
                    bbox_pred, axis_quality, _, joint_axis_out = (
                        self._axis_refine_from_boxes(
                            base_bboxes, level_ids, batch_inds,
                            score_prior=score_prior,
                            return_axis_out=True))
                else:
                    if refine_inds is not None:
                        refined_bboxes, refined_quality, _ = self._axis_refine_from_boxes(
                            base_bboxes[refine_inds],
                            level_ids[refine_inds],
                            batch_inds[refine_inds],
                            score_prior=score_prior[refine_inds])
                        bbox_pred = base_bboxes.clone()
                        bbox_pred[refine_inds] = refined_bboxes
                        axis_quality = base_bboxes.new_zeros((base_bboxes.size(0),))
                        axis_quality[refine_inds] = refined_quality
                    else:
                        bbox_pred, axis_quality, _ = self._axis_refine_from_boxes(
                            base_bboxes, level_ids, batch_inds,
                            score_prior=score_prior)
                if self.axis_inference_score_with_quality:
                    quality_factor = axis_quality.pow(self.axis_inference_quality_power).clamp(
                        min=self.axis_inference_quality_min,
                        max=self.axis_inference_quality_max)
                    if refine_selection_mask is not None:
                        quality_factor = torch.where(
                            refine_selection_mask,
                            quality_factor,
                            torch.ones_like(quality_factor))
                    if with_score_factors:
                        score_factor = score_factor * quality_factor
                    else:
                        scores = scores * quality_factor
                if use_joint_quality:
                    joint_quality = self._axis_slotsat_recall_score(
                        joint_axis_out, axis_quality.detach().clamp(0, 1),
                        bbox_pred[:, 2:4].abs().clamp(min=1.0))
                    if joint_quality is not None:
                        blend = min(max(self.axis_joint_quality_score_blend, 0.0), 1.0)
                        power = max(self.axis_joint_quality_score_power, 1e-6)
                        q_min = min(max(self.axis_joint_quality_score_min, 0.0), 1.0)
                        quality_factor = (
                            (1.0 - blend) +
                            blend * joint_quality.clamp(min=q_min, max=1.0).pow(power))
                        if with_score_factors:
                            score_factor = score_factor * quality_factor
                        else:
                            scores = scores * quality_factor
                if self.axis_recall_preserve_score:
                    # R10 recall lane: keep SLOT-SAT refined low-score candidates
                    # available to the official merge/eval stage without suppressing
                    # high-quality localization scores. The gate is geometry-aware
                    # but positive-only, so the base ranking is preserved whenever
                    # the original score is already above the learned floor.
                    eps = 1e-6
                    refined_wh = bbox_pred[:, 2:4].abs().clamp(min=1.0)
                    aspect = refined_wh.max(dim=-1).values / refined_wh.min(dim=-1).values.clamp(min=1.0)
                    q_tau = max(self.axis_recall_quality_tau, eps)
                    a_tau = max(self.axis_recall_aspect_tau, eps)
                    quality_gate = torch.sigmoid((axis_quality - self.axis_recall_quality_thr) / q_tau)
                    aspect_gate = torch.sigmoid((aspect - self.axis_recall_aspect_thr) / a_tau)
                    min_gate = min(max(self.axis_recall_min_gate, 0.0), 1.0)
                    recall_gate = (min_gate + (1.0 - min_gate) * aspect_gate) * quality_gate
                    if refine_selection_mask is not None:
                        recall_gate = recall_gate * refine_selection_mask.to(dtype=recall_gate.dtype)

                    if (candidate_quality_factor is not None and
                            self.axis_candidate_quality_score_gamma > 0):
                        cq = candidate_quality_factor.detach().clamp(0, 1).to(dtype=recall_gate.dtype)
                        cq_factor = 1.0 + self.axis_candidate_quality_score_gamma * (
                            cq - self.axis_candidate_quality_center)
                        cq_factor = cq_factor.clamp(
                            min=self.axis_candidate_quality_min_factor,
                            max=self.axis_candidate_quality_max_factor)
                        recall_gate = recall_gate * cq_factor
                    floor_min = min(max(self.axis_recall_score_floor, 0.0), 1.0)
                    floor_max = min(max(self.axis_recall_score_floor_max, floor_min), 1.0)
                    target_score = floor_min + (floor_max - floor_min) * recall_gate
                    if with_score_factors:
                        base_score = (scores * score_factor).clamp(min=eps, max=1.0)
                        target_score = torch.maximum(base_score, target_score.to(dtype=base_score.dtype))
                        required_factor = (target_score / scores.clamp(min=eps)).clamp(max=1.0)
                        score_factor = torch.maximum(score_factor, required_factor)
                    else:
                        scores = torch.maximum(scores, target_score.to(dtype=scores.dtype))

            if (self.axis_recall_preserve_score and
                    not (self.axis_inference_refine and self.axis_token_transformer is not None)):
                eps = 1e-6
                recall_bboxes = self.bbox_coder.decode(priors, bbox_pred, max_shape=img_shape)
                recall_wh = recall_bboxes[:, 2:4].abs().clamp(min=1.0)
                aspect = recall_wh.max(dim=-1).values / recall_wh.min(dim=-1).values.clamp(min=1.0)
                a_tau = max(self.axis_recall_aspect_tau, eps)
                aspect_gate = torch.sigmoid((aspect - self.axis_recall_aspect_thr) / a_tau)
                min_gate = min(max(self.axis_recall_min_gate, 0.0), 1.0)
                recall_gate = min_gate + (1.0 - min_gate) * aspect_gate

                if self.axis_recall_use_sat_quality:
                    batch_inds = priors.new_zeros((recall_bboxes.size(0),), dtype=torch.long)
                    level_ids = priors.new_full((recall_bboxes.size(0),), level_idx, dtype=torch.long)
                    _, sat_quality, _, axis_out = self._axis_refine_from_boxes(
                        recall_bboxes, level_ids, batch_inds, return_axis_out=True)
                    quality_terms = [sat_quality.detach().clamp(0, 1)]
                    quality_weights = [max(self.axis_recall_sat_quality_blend, 0.0)]
                    for key, weight in (
                            ('region_slot_quality', self.axis_recall_slot_quality_blend),
                            ('region_slot_fg_purity', self.axis_recall_fg_purity_blend),
                            ('region_slot_bd_reliability', self.axis_recall_bd_reliability_blend)):
                        value = axis_out.get(key, None) if isinstance(axis_out, dict) else None
                        if value is not None and value.numel() == recall_bboxes.size(0):
                            quality_terms.append(value.detach().to(dtype=sat_quality.dtype).clamp(0, 1))
                            quality_weights.append(max(float(weight), 0.0))
                    contrast_weight = max(float(self.axis_recall_slot_contrast_blend), 0.0)
                    if contrast_weight > 0 and isinstance(axis_out, dict):
                        contrast_terms = []
                        for key in ('region_slot_fg_bg_contrast_vec',
                                    'region_slot_bd_bg_contrast_vec'):
                            value = axis_out.get(key, None)
                            if value is not None and value.numel() == recall_bboxes.size(0):
                                contrast_terms.append(value.detach().to(dtype=sat_quality.dtype))
                        if contrast_terms:
                            contrast = sum(contrast_terms) / float(len(contrast_terms))
                            contrast_scale = max(float(self.axis_recall_slot_contrast_scale), 1e-6)
                            contrast = torch.tanh(
                                contrast / (math.sqrt(float(self.feat_channels)) * contrast_scale))
                            quality_terms.append(contrast.clamp(0, 1))
                            quality_weights.append(contrast_weight)
                    weight_sum = max(float(sum(quality_weights)), eps)
                    recall_quality = sum(w * q for w, q in zip(quality_weights, quality_terms)) / weight_sum
                    slotsat_blend = min(max(float(self.axis_slotsat_recall_score_blend), 0.0), 1.0)
                    if (self.use_axis_slotsat_recall_scorer and slotsat_blend > 0):
                        slotsat_recall = self._axis_slotsat_recall_score(
                            axis_out, sat_quality.detach().clamp(0, 1), recall_wh)
                        if slotsat_recall is not None and slotsat_recall.numel() == recall_quality.numel():
                            slotsat_recall = slotsat_recall.detach().to(dtype=recall_quality.dtype).clamp(0, 1)
                            recall_quality = (
                                (1.0 - slotsat_blend) * recall_quality +
                                slotsat_blend * slotsat_recall).clamp(0, 1)
                    q_tau = max(self.axis_recall_quality_tau, eps)
                    q_min_gate = min(max(self.axis_recall_quality_min_gate, 0.0), 1.0)
                    quality_gate = torch.sigmoid((recall_quality - self.axis_recall_quality_thr) / q_tau)
                    quality_gate = q_min_gate + (1.0 - q_min_gate) * quality_gate
                    recall_gate = recall_gate * quality_gate.to(dtype=recall_gate.dtype)
                if self.use_axis_recall_objectness and with_score_factors:
                    obj_gate = score_factor.detach().clamp(min=0.0, max=1.0)
                    obj_gate = obj_gate.pow(max(self.axis_recall_objectness_gate_power, 1e-6))
                    q_min_gate = min(max(self.axis_recall_quality_min_gate, 0.0), 1.0)
                    obj_gate = q_min_gate + (1.0 - q_min_gate) * obj_gate
                    recall_gate = recall_gate * obj_gate.to(dtype=recall_gate.dtype)
                if (candidate_quality_factor is not None and
                        self.axis_candidate_quality_score_gamma > 0):
                    cq = candidate_quality_factor.detach().clamp(0, 1).to(dtype=recall_gate.dtype)
                    cq_factor = 1.0 + self.axis_candidate_quality_score_gamma * (
                        cq - self.axis_candidate_quality_center)
                    cq_factor = cq_factor.clamp(
                        min=self.axis_candidate_quality_min_factor,
                        max=self.axis_candidate_quality_max_factor)
                    recall_gate = recall_gate * cq_factor

                floor_min = min(max(self.axis_recall_score_floor, 0.0), 1.0)
                floor_max = min(max(self.axis_recall_score_floor_max, floor_min), 1.0)
                target_score = floor_min + (floor_max - floor_min) * recall_gate
                if with_score_factors:
                    base_score = (scores * score_factor).clamp(min=eps, max=1.0)
                    target_score = torch.maximum(base_score, target_score.to(dtype=base_score.dtype))
                    required_factor = (target_score / scores.clamp(min=eps)).clamp(max=1.0)
                    score_factor = torch.maximum(score_factor, required_factor)
                else:
                    scores = torch.maximum(scores, target_score.to(dtype=scores.dtype))

            mlvl_bbox_preds.append(bbox_pred)
            mlvl_valid_priors.append(priors)
            mlvl_scores.append(scores)
            mlvl_labels.append(labels)

            if with_score_factors:
                mlvl_score_factors.append(score_factor)

        bbox_pred = torch.cat(mlvl_bbox_preds)
        if self.axis_inference_refine and self.axis_token_transformer is not None:
            bboxes = bbox_pred
        else:
            priors = cat_boxes(mlvl_valid_priors)
            bboxes = self.bbox_coder.decode(priors, bbox_pred, max_shape=img_shape)

        results = InstanceData()
        results.bboxes = RotatedBoxes(bboxes)
        results.scores = torch.cat(mlvl_scores)
        results.labels = torch.cat(mlvl_labels)
        if with_score_factors:
            results.score_factors = torch.cat(mlvl_score_factors)

        if self.rotation_agnostic_classes:
            bboxes = get_box_tensor(results.bboxes)
            for id in self.rotation_agnostic_classes:
                bboxes[results.labels == id, -1] = 0
            if self.agnostic_resize_classes:
                for id in self.agnostic_resize_classes:
                    bboxes[results.labels == id, 2:4] *= 0.85
            results.bboxes = RotatedBoxes(bboxes)

        results = self._bbox_post_process(
            results=results,
            cfg=cfg,
            rescale=rescale,
            with_nms=with_nms,
            img_meta=img_meta)

        return results
