# FASA

**Fourier-guided Autoregressive Orientation Learning with Structural Attention**

FASA addresses weakly supervised oriented object detection from horizontal
bounding boxes (HBBs). Since an HBB only provides the object extent and does not
specify its orientation, FASA combines global frequency-domain cues,
progressive orientation search, and object-aligned structural reasoning to
recover accurate oriented bounding boxes.

## Method overview

FASA consists of three connected components:

1. **Fourier-guided Autoregressive Orientation Learning (FAOL)** first extracts
   a global principal-axis reference from the directional Fourier response of an
   HBB region. An autoregressive search then evaluates local orientation
   hypotheses using gradient alignment, bilateral boundary structure, and
   projection anisotropy. The refined orientation provides complementary
   supervision and residual multi-view consistency for the detector.

2. **Role-Structured Region Aggregation (RSRA)** uses the estimated object axis
   to sample object-aligned features. It organizes mixed HBB evidence into
   latent foreground, boundary, and background roles, allowing regional context
   to be aggregated without losing the geometric correspondence of the sampled
   positions.

3. **Segmented Structural Attention (SSA)** models ordered structural tokens
   along the object axis. It captures position-dependent appearance and
   boundary variations, and predicts geometry corrections that support precise
   oriented localization.

Together, FAOL supplies a stable orientation reference, RSRA separates the
structural roles inside an HBB, and SSA performs object-aligned structural
reasoning for fine-grained OBB regression.

## Architecture

```text
HBB-supervised detector
          │
          ▼
Fourier directional reference ──► autoregressive orientation search
          │                                  │
          └──────────── orientation-guided feature sampling
                                             │
                                             ▼
                         RSRA: foreground / boundary / background roles
                                             │
                                             ▼
                         SSA: ordered axis-aligned structural tokens
                                             │
                                             ▼
                              refined oriented bounding boxes
```

## Code structure

```text
fasa/
└── models/
    ├── detectors/fasa_detector.py
    ├── dense_heads/fasa_head.py
    └── utils/
        ├── fourier_axis_estimator.py
        ├── segmented_axis_token_transformer.py
        └── pseudo_rbox_utils.py
```

The main model classes are registered as `FASA` and `FASAHead`:

```python
from fasa import FASA, FASAHead
```

FASA is implemented as an extension of the MMDetection/MMRotate oriented
detection framework.

## Supported benchmarks

The method is designed for remote-sensing oriented object detection and is
evaluated on DOTA, HRSC2016, SSDD, and HRSID.

## Citation

```bibtex
@article{ming2026fasa,
  title   = {Fourier-guided Autoregressive Orientation Learning with Structural Attention for Weakly Supervised Oriented Object Detection},
  author  = {Ming, Qi and Qu, Zhiyu and Huang, Zhanchao and Guo, Yufei and Zhao, Xudong and Pizurica, Aleksandra},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026}
}
```
