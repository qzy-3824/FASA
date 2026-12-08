"""Geometry-only pseudo rotated-box utilities.

All public angle helpers in this file use degrees for the main-axis direction
unless their docstring explicitly says radians.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import torch
except Exception:  # pragma: no cover - torch is available in the project env.
    torch = None


FALLBACK_REASON_NONE = 'none'
FALLBACK_REASON_DET = 'det_too_small'
FALLBACK_REASON_NEGATIVE = 'negative_size'
FALLBACK_REASON_NONFINITE = 'nan_or_inf'
FALLBACK_REASON_ASPECT = 'aspect_too_small'
FALLBACK_REASON_LENGTH = 'length_too_large'
FALLBACK_REASON_WIDTH = 'width_too_large'
FALLBACK_REASON_HBOX = 'invalid_hbox'
FALLBACK_REASON_UNKNOWN = 'unknown'
FALLBACK_REASON_SWAP_KEEP_THETA = 'raw_L_less_than_raw_W'


def clamp01(value: float) -> float:
    """Clamp a scalar to ``[0, 1]``."""
    return max(0.0, min(1.0, float(value)))


def sigmoid(value: float) -> float:
    """Compute a numerically stable scalar sigmoid."""
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def normalize_axis_angle_deg(theta: float) -> float:
    """Normalize an axis angle in degrees to ``[0, 180)``."""
    return float(theta) % 180.0


def axis_angle_error_deg(theta_pred: float, theta_gt: float) -> float:
    """Compute axis-angle error in degrees with 180-degree periodicity."""
    err = abs(normalize_axis_angle_deg(theta_pred) - normalize_axis_angle_deg(theta_gt)) % 180.0
    return float(min(err, 180.0 - err))


def fallback_rbox_size_from_hbox(bw: float,
                                 bh: float,
                                 aspect_prior: Optional[float] = None,
                                 eps: float = 1e-6) -> Tuple[float, float]:
    """Estimate conservative long/short sides when geometry is unstable."""
    bw = max(float(bw), eps)
    bh = max(float(bh), eps)
    if aspect_prior is None:
        long_side = 0.9 * math.sqrt(bw * bw + bh * bh)
        short_side = bw * bh / max(long_side, eps)
    else:
        aspect = max(float(aspect_prior), 1.0 + eps)
        area = 0.6 * bw * bh
        long_side = math.sqrt(max(area * aspect, eps))
        short_side = math.sqrt(max(area / aspect, eps))
    if long_side < short_side:
        long_side, short_side = short_side, long_side
    return float(long_side), float(short_side)


def _safe_float(value: float) -> Optional[float]:
    """Return a JSON-friendly float or ``None`` for non-finite values."""
    return float(value) if math.isfinite(float(value)) else None


def hbox_theta_to_rbox_geom(hbox: Sequence[float],
                            theta_deg: float,
                            det_thr: float = 0.10,
                            min_aspect_ratio: float = 1.2,
                            max_length_ratio: float = 1.2,
                            aspect_prior: Optional[float] = None,
                            keep_theta_fixed: bool = False,
                            eps: float = 1e-6) -> Tuple[List[float], Dict[str, object]]:
    """Convert HBox and predicted axis angle to geometry-only pseudo RBox.

    Args:
        hbox: Horizontal box ``[x1, y1, x2, y2]``.
        theta_deg: Predicted long-axis angle in degrees.
        det_thr: Threshold for closed-form geometry stability.
        min_aspect_ratio: Minimum valid ``L/W`` ratio.
        max_length_ratio: Max allowed long side relative to HBox diagonal.
        aspect_prior: Optional fallback aspect ratio prior.
        keep_theta_fixed: If true, never output ``theta + 90`` after an L/W
            swap. A raw ``L < W`` case becomes invalid and uses fallback size.
        eps: Numerical epsilon.

    Returns:
        ``(rbox, debug_info)`` where rbox is ``[cx, cy, L, W, theta_deg]``.
    """
    if len(hbox) != 4:
        raise ValueError('hbox must have four values [x1, y1, x2, y2]')
    x1, y1, x2, y2 = [float(v) for v in hbox]
    raw_bw = x2 - x1
    raw_bh = y2 - y1
    invalid_reasons: List[str] = []
    if raw_bw <= eps or raw_bh <= eps:
        invalid_reasons.append(FALLBACK_REASON_HBOX)
    bw = max(raw_bw, eps)
    bh = max(raw_bh, eps)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    theta = normalize_axis_angle_deg(theta_deg)
    theta_before_swap = theta
    theta_after_swap = theta
    rad = math.radians(theta)
    c = abs(math.cos(rad))
    s = abs(math.sin(rad))
    det = c * c - s * s
    diag = math.sqrt(bw * bw + bh * bh)

    raw_l = (c * bw - s * bh) / det if abs(det) > eps else float('nan')
    raw_w = (-s * bw + c * bh) / det if abs(det) > eps else float('nan')
    raw_aspect_ratio = raw_l / max(raw_w, eps) if math.isfinite(raw_l) and math.isfinite(raw_w) and raw_w > eps else None
    long_side = float(raw_l)
    short_side = float(raw_w)
    used_theta = theta
    swapped_lw = False
    swap_changed_theta = False

    if abs(det) < float(det_thr):
        invalid_reasons.append(FALLBACK_REASON_DET)
    if (not math.isfinite(long_side)) or (not math.isfinite(short_side)):
        invalid_reasons.append(FALLBACK_REASON_NONFINITE)
    if math.isfinite(long_side) and math.isfinite(short_side) and (long_side <= eps or short_side <= eps):
        invalid_reasons.append(FALLBACK_REASON_NEGATIVE)
    if math.isfinite(long_side) and long_side > max_length_ratio * diag:
        invalid_reasons.append(FALLBACK_REASON_LENGTH)
    if math.isfinite(short_side) and short_side > max_length_ratio * min(bw, bh):
        invalid_reasons.append(FALLBACK_REASON_WIDTH)

    raw_l_less_than_raw_w = bool(math.isfinite(long_side) and math.isfinite(short_side) and long_side < short_side)
    if not invalid_reasons:
        if raw_l_less_than_raw_w:
            if keep_theta_fixed:
                invalid_reasons.append(FALLBACK_REASON_SWAP_KEEP_THETA)
            else:
                long_side, short_side = short_side, long_side
                used_theta = normalize_axis_angle_deg(used_theta + 90.0)
                theta_after_swap = used_theta
                swapped_lw = True
                swap_changed_theta = True
        aspect_ratio_for_check = long_side / max(short_side, eps)
        if aspect_ratio_for_check < min_aspect_ratio:
            invalid_reasons.append(FALLBACK_REASON_ASPECT)

    fallback_used = bool(invalid_reasons)
    fallback_l = None
    fallback_w = None
    if fallback_used:
        fallback_l, fallback_w = fallback_rbox_size_from_hbox(bw, bh, aspect_prior=aspect_prior, eps=eps)
        long_side, short_side = fallback_l, fallback_w
        used_theta = theta
        theta_after_swap = theta
        swapped_lw = False
        swap_changed_theta = False

    aspect_ratio = long_side / max(short_side, eps)
    geom_conf = clamp01(abs(det) / 0.5)
    if fallback_used:
        geom_conf = 0.3 * geom_conf
    shape_conf = clamp01(sigmoid((aspect_ratio - 1.5) / 0.5))
    fallback_reason = invalid_reasons[0] if invalid_reasons else FALLBACK_REASON_NONE
    rbox = [float(cx), float(cy), float(long_side), float(short_side), float(used_theta)]
    debug_info: Dict[str, object] = dict(
        Bw=float(bw), Bh=float(bh), cx=float(cx), cy=float(cy), theta_input=float(theta),
        theta_output=float(used_theta), theta_before_swap=float(theta_before_swap),
        theta_after_swap=float(theta_after_swap), cos_abs=float(c), sin_abs=float(s),
        det=float(det), raw_L=_safe_float(raw_l), raw_W=_safe_float(raw_w),
        raw_aspect_ratio=_safe_float(raw_aspect_ratio) if raw_aspect_ratio is not None else None,
        geom_L=_safe_float(raw_l), geom_W=_safe_float(raw_w), diag=float(diag),
        final_L=float(long_side), final_W=float(short_side),
        final_aspect_ratio=float(aspect_ratio), aspect_ratio=float(aspect_ratio),
        geom_valid=not fallback_used, fallback_used=fallback_used,
        fallback_reason=fallback_reason, fallback_reasons=invalid_reasons,
        invalid_reasons=invalid_reasons, fallback_L=_safe_float(fallback_l) if fallback_l is not None else None,
        fallback_W=_safe_float(fallback_w) if fallback_w is not None else None,
        raw_L_less_than_raw_W=raw_l_less_than_raw_w, swapped_lw=swapped_lw,
        swap_changed_theta=swap_changed_theta, keep_theta_fixed=bool(keep_theta_fixed),
        geom_confidence=float(geom_conf), shape_confidence=float(shape_conf))
    return rbox, debug_info


def rbox_to_poly_deg(rbox: Sequence[float]) -> List[float]:
    """Convert ``[cx, cy, L, W, theta_deg]`` to polygon coordinates."""
    if len(rbox) != 5:
        raise ValueError('rbox must have five values [cx, cy, L, W, theta_deg]')
    cx, cy, long_side, short_side, theta_deg = [float(v) for v in rbox]
    theta = math.radians(normalize_axis_angle_deg(theta_deg))
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    half_l = long_side * 0.5
    half_w = short_side * 0.5
    corners = [
        (cx - half_l * ux - half_w * vx, cy - half_l * uy - half_w * vy),
        (cx + half_l * ux - half_w * vx, cy + half_l * uy - half_w * vy),
        (cx + half_l * ux + half_w * vx, cy + half_l * uy + half_w * vy),
        (cx - half_l * ux + half_w * vx, cy - half_l * uy + half_w * vy),
    ]
    return [float(v) for point in corners for v in point]


def polygon_to_axis_angle_deg(poly: Sequence[float]) -> float:
    """Compute polygon main-axis angle in degrees from its longest edge."""
    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
    if len(pts) < 2:
        raise ValueError('polygon must contain at least two points')
    best_len = -1.0
    best_angle = 0.0
    for idx, p1 in enumerate(pts):
        p2 = pts[(idx + 1) % len(pts)]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = dx * dx + dy * dy
        if length > best_len:
            best_len = length
            best_angle = math.degrees(math.atan2(dy, dx))
    return normalize_axis_angle_deg(best_angle)


def polygon_center(poly: Sequence[float]) -> Tuple[float, float]:
    """Return the arithmetic center of polygon vertices."""
    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
    if not pts:
        raise ValueError('empty polygon')
    return (sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))


def polygon_edge_lengths(poly: Sequence[float]) -> List[float]:
    """Return polygon edge lengths."""
    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
    return [math.hypot(pts[(i + 1) % len(pts)][0] - pts[i][0],
                       pts[(i + 1) % len(pts)][1] - pts[i][1]) for i in range(len(pts))]


def _polygon_area_pts(points: Sequence[Tuple[float, float]]) -> float:
    """Compute signed polygon area from points."""
    if len(points) < 3:
        return 0.0
    area = 0.0
    for idx, p1 in enumerate(points):
        p2 = points[(idx + 1) % len(points)]
        area += p1[0] * p2[1] - p2[0] * p1[1]
    return 0.5 * area


def polygon_area(poly: Sequence[float]) -> float:
    """Compute absolute polygon area using the shoelace formula."""
    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
    return abs(_polygon_area_pts(pts))


def _inside_half_plane(point: Tuple[float, float],
                       edge_start: Tuple[float, float],
                       edge_end: Tuple[float, float],
                       orientation: float) -> bool:
    """Check if point is inside one clipping edge."""
    cross = ((edge_end[0] - edge_start[0]) * (point[1] - edge_start[1])
             - (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0]))
    return cross * orientation >= -1e-9


def _line_intersection(p1: Tuple[float, float], p2: Tuple[float, float],
                       q1: Tuple[float, float], q2: Tuple[float, float]) -> Tuple[float, float]:
    """Return line intersection for two infinite lines."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-12:
        return p2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return float(px), float(py)


def _convex_clip(subject: List[Tuple[float, float]],
                 clipper: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Clip a convex subject polygon by a convex clipper polygon."""
    if not subject or not clipper:
        return []
    orientation = 1.0 if _polygon_area_pts(clipper) >= 0 else -1.0
    output = subject
    for idx, q1 in enumerate(clipper):
        q2 = clipper[(idx + 1) % len(clipper)]
        input_list = output
        output = []
        if not input_list:
            break
        prev = input_list[-1]
        prev_inside = _inside_half_plane(prev, q1, q2, orientation)
        for cur in input_list:
            cur_inside = _inside_half_plane(cur, q1, q2, orientation)
            if cur_inside:
                if not prev_inside:
                    output.append(_line_intersection(prev, cur, q1, q2))
                output.append(cur)
            elif prev_inside:
                output.append(_line_intersection(prev, cur, q1, q2))
            prev, prev_inside = cur, cur_inside
    return output


def polygon_iou(poly1: Sequence[float], poly2: Sequence[float]) -> float:
    """Compute polygon IoU for convex polygons."""
    try:
        from shapely.geometry import Polygon  # type: ignore
        p1 = Polygon([(float(poly1[i]), float(poly1[i + 1])) for i in range(0, len(poly1), 2)])
        p2 = Polygon([(float(poly2[i]), float(poly2[i + 1])) for i in range(0, len(poly2), 2)])
        if not p1.is_valid or not p2.is_valid:
            return 0.0
        union = p1.union(p2).area
        return 0.0 if union <= 0 else float(p1.intersection(p2).area / union)
    except Exception:
        pts1 = [(float(poly1[i]), float(poly1[i + 1])) for i in range(0, len(poly1), 2)]
        pts2 = [(float(poly2[i]), float(poly2[i + 1])) for i in range(0, len(poly2), 2)]
        area1 = abs(_polygon_area_pts(pts1))
        area2 = abs(_polygon_area_pts(pts2))
        if area1 <= 0.0 or area2 <= 0.0:
            return 0.0
        inter_pts = _convex_clip(pts1, pts2)
        inter_area = abs(_polygon_area_pts(inter_pts))
        union = area1 + area2 - inter_area
        return 0.0 if union <= 0.0 else float(max(0.0, inter_area) / union)


# Backward-compatible radian helpers kept for older local experiments.
def normalize_angle(angle, period=math.pi, offset=-math.pi / 2):
    """Normalize a radian angle into ``[offset, offset + period)``."""
    if torch is not None and torch.is_tensor(angle):
        return torch.remainder(angle - offset, period) + offset
    return ((angle - offset) % period) + offset


def angle_error(pred_angle, target_angle):
    """Compute main-axis angular error in radians with pi periodicity."""
    diff = normalize_angle(pred_angle - target_angle, period=math.pi, offset=-math.pi / 2)
    return diff.abs() if torch is not None and torch.is_tensor(diff) else abs(diff)


def hbox_to_rbox(hbox, angle=0.0):
    """Convert HBoxes to simple radian-angle rboxes for compatibility."""
    if torch is None:
        raise ImportError('torch is required for hbox_to_rbox')
    if not torch.is_tensor(hbox):
        hbox = torch.as_tensor(hbox, dtype=torch.float32)
    x1, y1, x2, y2 = hbox.unbind(dim=-1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w = (x2 - x1).clamp(min=0)
    h = (y2 - y1).clamp(min=0)
    angle_tensor = torch.as_tensor(angle, dtype=hbox.dtype, device=hbox.device).expand_as(cx)
    return torch.stack([cx, cy, w, h, angle_tensor], dim=-1)


def rbox_to_hbox(rbox):
    """Convert simple center-size rboxes to HBoxes for compatibility."""
    if torch is None:
        raise ImportError('torch is required for rbox_to_hbox')
    if not torch.is_tensor(rbox):
        rbox = torch.as_tensor(rbox, dtype=torch.float32)
    cx, cy, w, h, _ = rbox.unbind(dim=-1)
    return torch.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dim=-1)


def build_pseudo_rbox(hbox, theta, long_scale=1.0, short_scale=1.0):
    """Build a simple scaled pseudo rbox for compatibility with old scripts."""
    rbox = hbox_to_rbox(hbox, theta).clone()
    rbox[..., 2] = rbox[..., 2] * long_scale
    rbox[..., 3] = rbox[..., 3] * short_scale
    rbox[..., 4] = normalize_angle(rbox[..., 4])
    return rbox
