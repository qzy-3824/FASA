# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json
import math
from typing import Tuple, Union

import torch
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.models.utils import unpack_gt_instances
from mmdet.structures import DetDataSample, SampleList
from mmdet.structures.bbox import get_box_tensor
from mmdet.utils import ConfigType, InstanceList, OptConfigType, OptMultiConfig
from torch import Tensor
from torch.nn.functional import grid_sample
from torchvision import transforms

from mmrotate.registry import MODELS
from mmrotate.structures.bbox import RotatedBoxes


@MODELS.register_module(name='FASA')
class FASA(SingleStageDetector):
    """FASA detector with Fourier-guided orientation learning."""

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 crop_size: Tuple[int, int] = (768, 768),
                 padding: str = 'reflection',
                 view_range: Tuple[float, float] = (0.25, 0.75),
                 ar_teacher_file: str = '',
                 ar_aux_teacher_file: str = '',
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 **kwargs) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        self.crop_size = crop_size
        self.padding = padding
        self.view_range = view_range
        self.ar_teacher_map = self._load_ar_teacher(ar_teacher_file)
        self.ar_aux_teacher_map = self._load_ar_teacher(ar_aux_teacher_file)

    @staticmethod
    def _load_ar_teacher(path: str) -> dict:
        if not path:
            return {}
        with open(path) as f:
            payload = json.load(f)
        if 'images' in payload:
            return {str(k): v for k, v in payload['images'].items()}
        return {str(k): v for k, v in payload.items()}

    @staticmethod
    def _wrap_pi_half(angle: Tensor) -> Tensor:
        return (angle + math.pi / 2) % math.pi - math.pi / 2

    def _attach_ar_angles(self, batch_gt_instances: InstanceList,
                          batch_data_samples: SampleList) -> None:
        for gt_instances, data_sample in zip(batch_gt_instances, batch_data_samples):
            gt_bboxes = get_box_tensor(gt_instances.bboxes)
            if len(gt_bboxes) == 0:
                gt_instances.ar_angles = gt_bboxes.new_zeros((0,))
                gt_instances.ar_qualities = gt_bboxes.new_zeros((0,))
                continue
            img_id = str(data_sample.metainfo.get('img_id', ''))
            rows = self.ar_teacher_map.get(img_id, [])
            if not rows:
                gt_instances.ar_angles = self._wrap_pi_half(gt_bboxes[:, 4])
                gt_instances.ar_qualities = gt_bboxes.new_zeros((len(gt_bboxes),))
                continue
            teacher_boxes = []
            teacher_angles = []
            teacher_qualities = []
            for row in rows:
                box = row.get('bbox', row.get('hbox'))
                if box is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                teacher_boxes.append([x1, y1, x2, y2])
                if 'theta_rad' in row:
                    teacher_angles.append(float(row['theta_rad']))
                else:
                    teacher_angles.append(math.radians(float(row.get('theta_deg', row.get('theta', 0.0)))))
                teacher_qualities.append(float(row.get('quality', 0.0)))
            if not teacher_boxes:
                gt_instances.ar_angles = self._wrap_pi_half(gt_bboxes[:, 4])
                gt_instances.ar_qualities = gt_bboxes.new_zeros((len(gt_bboxes),))
                continue
            tboxes = gt_bboxes.new_tensor(teacher_boxes)
            tangles = gt_bboxes.new_tensor(teacher_angles)
            tqualities = gt_bboxes.new_tensor(teacher_qualities)

            # The AR teacher is stored in the pre-pipeline image frame, while
            # HRSC training may already have applied RandomFlip.  Transform
            # both the teacher hboxes and angles before matching; otherwise a
            # flipped image receives an angle target from the unflipped frame.
            if data_sample.metainfo.get('flip', False):
                direction = data_sample.metainfo.get('flip_direction')
                img_shape = data_sample.metainfo.get('img_shape')
                if direction in ('horizontal', 'vertical', 'diagonal'):
                    if img_shape is None:
                        raise KeyError(
                            'img_shape is required to transform AR teachers '
                            'after RandomFlip.')
                    img_h, img_w = int(img_shape[0]), int(img_shape[1])
                    if direction in ('horizontal', 'diagonal'):
                        x1 = tboxes[:, 0].clone()
                        x2 = tboxes[:, 2].clone()
                        tboxes[:, 0] = img_w - x2
                        tboxes[:, 2] = img_w - x1
                    if direction in ('vertical', 'diagonal'):
                        y1 = tboxes[:, 1].clone()
                        y2 = tboxes[:, 3].clone()
                        tboxes[:, 1] = img_h - y2
                        tboxes[:, 3] = img_h - y1
                    if direction in ('horizontal', 'vertical'):
                        tangles = -tangles

            gx1 = gt_bboxes[:, 0] - gt_bboxes[:, 2] / 2
            gy1 = gt_bboxes[:, 1] - gt_bboxes[:, 3] / 2
            gx2 = gt_bboxes[:, 0] + gt_bboxes[:, 2] / 2
            gy2 = gt_bboxes[:, 1] + gt_bboxes[:, 3] / 2
            gboxes = torch.stack([gx1, gy1, gx2, gy2], dim=1)
            cost = torch.cdist(gboxes, tboxes, p=1)
            match = cost.argmin(dim=1)
            gt_instances.ar_angles = self._wrap_pi_half(tangles[match])
            gt_instances.ar_qualities = tqualities[match]

    def _attach_ar_aux_angles(self, batch_gt_instances: InstanceList,
                              batch_data_samples: SampleList) -> None:
        if not self.ar_aux_teacher_map:
            for gt_instances in batch_gt_instances:
                gt_bboxes = get_box_tensor(gt_instances.bboxes)
                gt_instances.ar_aux_angles = gt_bboxes.new_zeros((len(gt_bboxes),))
                gt_instances.ar_aux_qualities = gt_bboxes.new_zeros((len(gt_bboxes),))
            return

        for gt_instances, data_sample in zip(batch_gt_instances, batch_data_samples):
            gt_bboxes = get_box_tensor(gt_instances.bboxes)
            if len(gt_bboxes) == 0:
                gt_instances.ar_aux_angles = gt_bboxes.new_zeros((0,))
                gt_instances.ar_aux_qualities = gt_bboxes.new_zeros((0,))
                continue
            img_id = str(data_sample.metainfo.get('img_id', ''))
            rows = self.ar_aux_teacher_map.get(img_id, [])
            if not rows:
                gt_instances.ar_aux_angles = gt_bboxes.new_zeros((len(gt_bboxes),))
                gt_instances.ar_aux_qualities = gt_bboxes.new_zeros((len(gt_bboxes),))
                continue
            teacher_boxes = []
            teacher_angles = []
            teacher_qualities = []
            for row in rows:
                box = row.get('bbox', row.get('hbox'))
                if box is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                teacher_boxes.append([x1, y1, x2, y2])
                if 'theta_rad' in row:
                    teacher_angles.append(float(row['theta_rad']))
                else:
                    teacher_angles.append(math.radians(float(row.get('theta_deg', row.get('theta', 0.0)))))
                teacher_qualities.append(float(row.get('quality', 0.0)))
            if not teacher_boxes:
                gt_instances.ar_aux_angles = gt_bboxes.new_zeros((len(gt_bboxes),))
                gt_instances.ar_aux_qualities = gt_bboxes.new_zeros((len(gt_bboxes),))
                continue
            tboxes = gt_bboxes.new_tensor(teacher_boxes)
            tangles = gt_bboxes.new_tensor(teacher_angles)
            tqualities = gt_bboxes.new_tensor(teacher_qualities)

            if data_sample.metainfo.get('flip', False):
                direction = data_sample.metainfo.get('flip_direction')
                img_shape = data_sample.metainfo.get('img_shape')
                if direction in ('horizontal', 'vertical', 'diagonal'):
                    if img_shape is None:
                        raise KeyError(
                            'img_shape is required to transform AR teachers '
                            'after RandomFlip.')
                    img_h, img_w = int(img_shape[0]), int(img_shape[1])
                    if direction in ('horizontal', 'diagonal'):
                        x1 = tboxes[:, 0].clone()
                        x2 = tboxes[:, 2].clone()
                        tboxes[:, 0] = img_w - x2
                        tboxes[:, 2] = img_w - x1
                    if direction in ('vertical', 'diagonal'):
                        y1 = tboxes[:, 1].clone()
                        y2 = tboxes[:, 3].clone()
                        tboxes[:, 1] = img_h - y2
                        tboxes[:, 3] = img_h - y1
                    if direction in ('horizontal', 'vertical'):
                        tangles = -tangles

            gx1 = gt_bboxes[:, 0] - gt_bboxes[:, 2] / 2
            gy1 = gt_bboxes[:, 1] - gt_bboxes[:, 3] / 2
            gx2 = gt_bboxes[:, 0] + gt_bboxes[:, 2] / 2
            gy2 = gt_bboxes[:, 1] + gt_bboxes[:, 3] / 2
            gboxes = torch.stack([gx1, gy1, gx2, gy2], dim=1)
            cost = torch.cdist(gboxes, tboxes, p=1)
            match = cost.argmin(dim=1)
            gt_instances.ar_aux_angles = self._wrap_pi_half(tangles[match])
            gt_instances.ar_aux_qualities = tqualities[match]

    def rotate_crop(
            self,
            batch_inputs: Tensor,
            rot: float = 0.,
            size: Tuple[int, int] = (768, 768),
            batch_gt_instances: InstanceList = None,
            padding: str = 'reflection') -> Tuple[Tensor, InstanceList]:
        """

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            rot (float): Angle of view rotation. Defaults to 0.
            size (tuple[int]): Crop size from image center.
                Defaults to (768, 768).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance.  It usually includes ``bboxes`` and ``labels``
                attributes.
            padding (str): Padding method of image black edge.
                Defaults to 'reflection'.

        Returns:
            Processed batch_inputs (Tensor) and batch_gt_instances
            (list[:obj:`InstanceData`])
        """
        device = batch_inputs.device
        n, c, h, w = batch_inputs.shape
        size_h, size_w = size
        crop_h = (h - size_h) // 2
        crop_w = (w - size_w) // 2
        if rot != 0:
            cosa, sina = math.cos(rot), math.sin(rot)
            tf = batch_inputs.new_tensor([[cosa, -sina], [sina, cosa]],
                                         dtype=torch.float)
            x_range = torch.linspace(-1, 1, w, device=device)
            y_range = torch.linspace(-1, 1, h, device=device)
            y, x = torch.meshgrid(y_range, x_range)
            grid = torch.stack([x, y], -1).expand([n, -1, -1, -1])
            grid = grid.reshape(-1, 2).matmul(tf).view(n, h, w, 2)
            # rotate
            batch_inputs = grid_sample(
                batch_inputs, grid, 'bilinear', padding, align_corners=True)
            if batch_gt_instances is not None:
                for i, gt_instances in enumerate(batch_gt_instances):
                    gt_bboxes = get_box_tensor(gt_instances.bboxes)
                    xy, wh, a = gt_bboxes[..., :2], gt_bboxes[
                        ..., 2:4], gt_bboxes[..., [4]]
                    ctr = tf.new_tensor([[w / 2, h / 2]])
                    xy = (xy - ctr).matmul(tf.T) + ctr
                    a = a + rot
                    rot_gt_bboxes = torch.cat([xy, wh, a], dim=-1)
                    batch_gt_instances[i].bboxes = RotatedBoxes(rot_gt_bboxes)
        batch_inputs = batch_inputs[..., crop_h:crop_h + size_h,
                                    crop_w:crop_w + size_w]
        if batch_gt_instances is None:
            return batch_inputs
        else:
            for i, gt_instances in enumerate(batch_gt_instances):
                gt_bboxes = get_box_tensor(gt_instances.bboxes)
                xy, wh, a = gt_bboxes[..., :2], gt_bboxes[...,
                                                          2:4], gt_bboxes[...,
                                                                          [4]]
                xy = xy - xy.new_tensor([[crop_w, crop_h]])
                crop_gt_bboxes = torch.cat([xy, wh, a], dim=-1)
                batch_gt_instances[i].bboxes = RotatedBoxes(crop_gt_bboxes)

            return batch_inputs, batch_gt_instances

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        batch_gt_instances, _, _ = unpack_gt_instances(batch_data_samples)
        self._attach_ar_angles(batch_gt_instances, batch_data_samples)
        self._attach_ar_aux_angles(batch_gt_instances, batch_data_samples)

        # Crop original images and gts
        batch_inputs, batch_gt_instances = self.rotate_crop(
            batch_inputs, 0, self.crop_size, batch_gt_instances, self.padding)
        offset = 1
        for gt_instances in batch_gt_instances:
            gt_instances.bid = torch.arange(
                0,
                len(gt_instances.bboxes),
                1,
                device=gt_instances.bboxes.device) + offset + 0.2
            offset += len(gt_instances.bboxes)

        # Generate rotated images and gts
        rot = math.pi * (
            torch.rand(1, device=batch_inputs.device) *
            (self.view_range[1] - self.view_range[0]) + self.view_range[0])
        batch_gt_rot = copy.deepcopy(batch_gt_instances)
        batch_inputs_rot, batch_gt_rot = self.rotate_crop(
            batch_inputs, rot, self.crop_size, batch_gt_rot, self.padding)
        for gt_instances in batch_gt_rot:
            gt_instances.ar_angles = self._wrap_pi_half(gt_instances.ar_angles + rot)
            if hasattr(gt_instances, 'ar_aux_angles'):
                gt_instances.ar_aux_angles = self._wrap_pi_half(
                    gt_instances.ar_aux_angles + rot)
        offset = 1
        for gt_instances in batch_gt_rot:
            gt_instances.bid = torch.arange(
                0,
                len(gt_instances.bboxes),
                1,
                device=gt_instances.bboxes.device) + offset + 0.4
            offset += len(gt_instances.bboxes)

        # Generate flipped images and gts
        batch_inputs_flp = transforms.functional.vflip(batch_inputs)
        batch_gt_flp = copy.deepcopy(batch_gt_instances)
        offset = 1
        for gt_instances in batch_gt_flp:
            gt_instances.bboxes.flip_(batch_inputs.shape[2:4], 'vertical')
            gt_instances.ar_angles = self._wrap_pi_half(-gt_instances.ar_angles)
            if hasattr(gt_instances, 'ar_aux_angles'):
                gt_instances.ar_aux_angles = self._wrap_pi_half(
                    -gt_instances.ar_aux_angles)
            gt_instances.bid = torch.arange(
                0,
                len(gt_instances.bboxes),
                1,
                device=gt_instances.bboxes.device) + offset + 0.6
            offset += len(gt_instances.bboxes)

        # Concat original/rotated/flipped images and gts
        batch_inputs_all = torch.cat(
            (batch_inputs, batch_inputs_rot, batch_inputs_flp))
        batch_data_samples_all = []
        for gt_instances in batch_gt_instances + batch_gt_rot + batch_gt_flp:
            data_sample = DetDataSample()
            data_sample.gt_instances = gt_instances
            batch_data_samples_all.append(data_sample)

        feat = self.extract_feat(batch_inputs_all)
        losses = self.bbox_head.loss(feat, batch_data_samples_all)

        return losses
