"""Offline Fourier principal-axis estimation for response maps.

This module is intentionally independent from FAAHead/FAAFusionFPN. FAA's
original Fourier code works on 7x7 learned RoI features or local FPN patches and
is part of the detector forward path. The utilities here work on standalone 2D
maps, such as HBox crops, edge maps, and non-learning seed responses, for offline
analysis only.
"""

from typing import Any, Dict, Tuple, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def normalize_axis_angle_deg(theta: float) -> float:
    """Normalize an axis angle in degrees to the range ``[0, 180)``."""
    return float(theta % 180.0)


def axis_angle_error_deg(theta_pred: float, theta_gt: float) -> float:
    """Return axis-angle error in degrees with 180-degree periodicity.

    The returned value is in ``[0, 90]`` because an unoriented principal axis is
    equivalent after a 180-degree rotation.
    """
    diff = abs(normalize_axis_angle_deg(theta_pred) - normalize_axis_angle_deg(theta_gt)) % 180.0
    return float(min(diff, 180.0 - diff))


def polygon_to_axis_angle_deg(poly: ArrayLike) -> float:
    """Estimate the GT long-axis angle in degrees from a 4-point polygon.

    Args:
        poly: Polygon coordinates with shape ``[4, 2]`` or flattened length 8.

    Returns:
        float: Long-edge axis direction in degrees, normalized to ``[0, 180)``.
    """
    pts = _to_numpy(poly).astype(np.float64).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f'expected 4 polygon points, got shape {pts.shape}')
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    if not np.all(np.isfinite(lengths)) or float(lengths.max()) <= 0:
        raise ValueError('invalid polygon for axis-angle estimation')
    edge = edges[int(np.argmax(lengths))]
    theta = np.degrees(np.arctan2(edge[1], edge[0]))
    return normalize_axis_angle_deg(float(theta))


def _to_numpy(response_map: ArrayLike) -> np.ndarray:
    """Convert a numpy array or torch tensor to a CPU numpy array."""
    if isinstance(response_map, torch.Tensor):
        return response_map.detach().cpu().float().numpy()
    return np.asarray(response_map)


def _prepare_2d_map(response_map: ArrayLike, eps: float) -> np.ndarray:
    """Convert an input response map to a normalized float32 ``[H, W]`` array."""
    arr = _to_numpy(response_map).astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f'response_map must reduce to [H,W], got shape {arr.shape}')
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError('response_map is empty or contains non-finite values')
    arr = arr - float(arr.min())
    denom = float(arr.max())
    if denom > eps:
        arr = arr / denom
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return arr.astype(np.float32)


def _hann2d(height: int, width: int) -> np.ndarray:
    """Create a 2D Hann window as ``float32``."""
    return np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)


class FourierAxisEstimator:
    """Estimate a coarse spatial principal axis from a 2D map using FFT energy.

    Args:
        num_angle_bins: Number of bins over ``[0, 180)`` degrees.
        remove_dc_radius: Radius around the shifted FFT center to suppress DC.
        use_hann_window: Whether to reduce crop-boundary artifacts.
        freq_to_spatial_offset: Degree offset from frequency direction to spatial
            axis direction. Use ``90.0`` for the common perpendicular relation,
            and ``0.0`` to check 90-degree confusion.
        eps: Numerical stability value.
    """

    def __init__(self,
                 num_angle_bins: int = 180,
                 remove_dc_radius: int = 3,
                 use_hann_window: bool = True,
                 freq_to_spatial_offset: float = 90.0,
                 eps: float = 1e-6) -> None:
        if num_angle_bins <= 0:
            raise ValueError('num_angle_bins must be positive')
        if remove_dc_radius < 0:
            raise ValueError('remove_dc_radius must be non-negative')
        self.num_angle_bins = int(num_angle_bins)
        self.remove_dc_radius = int(remove_dc_radius)
        self.use_hann_window = bool(use_hann_window)
        self.freq_to_spatial_offset = float(freq_to_spatial_offset)
        self.eps = float(eps)

    def estimate(self, response_map: ArrayLike) -> Tuple[float, float, Dict[str, Any]]:
        """Estimate a spatial principal-axis angle from one 2D response map.

        Args:
            response_map: Numpy array or torch tensor with shape ``[H, W]`` or
                singleton-channel variants such as ``[1, H, W]``.

        Returns:
            tuple: ``(theta_deg, confidence, debug_info)``. ``theta_deg`` is in
            degrees and normalized to ``[0, 180)``.
        """
        original = _prepare_2d_map(response_map, self.eps)
        work = original - float(original.mean())
        if self.use_hann_window:
            work = work * _hann2d(work.shape[0], work.shape[1])

        spectrum = np.fft.fftshift(np.fft.fft2(work))
        magnitude = np.abs(spectrum).astype(np.float32)
        height, width = magnitude.shape
        cy = (height - 1) * 0.5
        cx = (width - 1) * 0.5
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        if self.remove_dc_radius > 0:
            magnitude = magnitude.copy()
            magnitude[dist <= float(self.remove_dc_radius)] = 0.0

        angle = np.degrees(np.arctan2(yy - cy, xx - cx))
        angle = np.mod(angle, 180.0)
        bin_ids = np.floor(angle / 180.0 * self.num_angle_bins).astype(np.int64)
        bin_ids = np.clip(bin_ids, 0, self.num_angle_bins - 1)
        angle_energy = np.bincount(
            bin_ids.reshape(-1), weights=magnitude.reshape(-1), minlength=self.num_angle_bins
        ).astype(np.float32)
        angle_bins = (np.arange(self.num_angle_bins, dtype=np.float32) + 0.5) * 180.0 / self.num_angle_bins

        if float(angle_energy.sum()) <= self.eps:
            theta_freq = 0.0
            confidence = 0.0
        else:
            best_idx = int(np.argmax(angle_energy))
            theta_freq = float(angle_bins[best_idx])
            mean_energy = float(angle_energy.mean())
            confidence = float(angle_energy[best_idx] / (mean_energy + self.eps))

        theta_spatial = normalize_axis_angle_deg(theta_freq + self.freq_to_spatial_offset)
        debug_info: Dict[str, Any] = dict(
            normalized_input=original,
            centered_input=work.astype(np.float32),
            spectrum=magnitude,
            angle_bins=angle_bins,
            angle_energy=angle_energy,
            theta_freq_deg=theta_freq,
            theta_spatial_deg=theta_spatial,
            confidence=confidence,
            num_angle_bins=self.num_angle_bins,
            remove_dc_radius=self.remove_dc_radius,
            use_hann_window=self.use_hann_window,
            freq_to_spatial_offset=self.freq_to_spatial_offset,
        )
        return theta_spatial, confidence, debug_info

    def __call__(self, response_map: ArrayLike) -> Tuple[float, float, Dict[str, Any]]:
        """Alias for :meth:`estimate`."""
        return self.estimate(response_map)


def estimate_axis_from_response(response_map: ArrayLike,
                                num_angle_bins: int = 180,
                                remove_dc_radius: int = 3,
                                use_hann_window: bool = True,
                                freq_to_spatial_offset: float = 90.0,
                                eps: float = 1e-6) -> Tuple[float, float, Dict[str, Any]]:
    """Functional interface for offline Fourier axis estimation."""
    estimator = FourierAxisEstimator(
        num_angle_bins=num_angle_bins,
        remove_dc_radius=remove_dc_radius,
        use_hann_window=use_hann_window,
        freq_to_spatial_offset=freq_to_spatial_offset,
        eps=eps)
    return estimator.estimate(response_map)
