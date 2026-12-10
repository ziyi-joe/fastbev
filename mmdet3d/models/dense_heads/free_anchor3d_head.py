# Copyright (c) OpenMMLab. All rights reserved.
import torch
from mmcv.runner import force_fp32
from torch.nn import functional as F
from mmcv.runner import get_dist_info

from mmdet.core import multi_apply
from mmdet3d.core.bbox import bbox_overlaps_nearest_3d
from mmdet.models import HEADS
from .anchor3d_head import Anchor3DHead
from .train_mixins import get_direction_target
import ipdb


@HEADS.register_module()
class FreeAnchor3DHead(Anchor3DHead):
    r"""`FreeAnchor <https://arxiv.org/abs/1909.02466>`_ head for 3D detection.

    Note:
        This implementation is directly modified from the `mmdet implementation
        <https://github.com/open-mmlab/mmdetection/blob/master/mmdet/models/dense_heads/free_anchor_retina_head.py>`_.
        We find it also works on 3D detection with minor modification, i.e.,
        different hyper-parameters and a additional direction classifier.

    Args:
        pre_anchor_topk (int): Number of boxes that be token in each bag.
        bbox_thr (float): The threshold of the saturated linear function. It is
            usually the same with the IoU threshold used in NMS.
        gamma (float): Gamma parameter in focal loss.
        alpha (float): Alpha parameter in focal loss.
        kwargs (dict): Other arguments are the same as those in :class:`Anchor3DHead`.
    """  # noqa: E501

    def __init__(self,
                 pre_anchor_topk=50,
                 bbox_thr=0.6,
                 gamma=2.0,
                 alpha=0.5,
                 init_cfg=None,
                 pos_loss_weight=1,
                 neg_loss_weight=1,
                 ignored_labels=None,
                 vel_loss_weight=0.0,
                 vel_loss_beta=0.5,
                 use_gt_score_weight=False,
                 ignore_radius_m=2.0,
                 pseudo_ignore_x_min=None,
                 pseudo_vel_weight=0.3,
                 **kwargs):
        super().__init__(init_cfg=init_cfg, **kwargs)
        self.pre_anchor_topk = pre_anchor_topk
        self.bbox_thr = bbox_thr
        self.gamma = gamma
        self.alpha = alpha
        self.pos_loss_weight = pos_loss_weight
        self.neg_loss_weight = neg_loss_weight
        self.vel_loss_weight = float(vel_loss_weight)
        self.vel_loss_beta = float(vel_loss_beta)
        self.use_gt_score_weight = bool(use_gt_score_weight)
        self.ignore_radius_m = float(ignore_radius_m)
        self.pseudo_ignore_x_min = (
            None if pseudo_ignore_x_min is None else float(pseudo_ignore_x_min)
        )
        self.pseudo_vel_weight = float(pseudo_vel_weight)
        # Class ids kept in the head, but neither their GT nor their cls
        # channel contributes to the detection loss.
        self.ignored_labels = [] if ignored_labels is None else [
            int(x) for x in ignored_labels
        ]

    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'dir_cls_preds'))
    def loss(self,
             cls_scores,
             bbox_preds,
             dir_cls_preds,
             gt_bboxes,
             gt_labels,
             input_metas,
             gt_bboxes_ignore=None,
             gt_score_weights=None,
             is_pseudo=None):
        """Calculate loss of FreeAnchor head.

        Args:
            cls_scores (list[torch.Tensor]): Classification scores of
                different samples.
            bbox_preds (list[torch.Tensor]): Box predictions of
                different samples
            dir_cls_preds (list[torch.Tensor]): Direction predictions of
                different samples
            gt_bboxes (list[:obj:`BaseInstance3DBoxes`]): Ground truth boxes.
            gt_labels (list[torch.Tensor]): Ground truth labels.
            input_metas (list[dict]): List of input meta information.
            gt_bboxes_ignore (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth boxes that should be ignored. Defaults to None.

        Returns:
            dict[str, torch.Tensor]: Loss items.

                - positive_bag_loss (torch.Tensor): Loss of positive samples.
                - negative_bag_loss (torch.Tensor): Loss of negative samples.
        """
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.anchor_generator.num_levels

        anchor_list = self.get_anchors(featmap_sizes, input_metas)
        anchors = [torch.cat(anchor) for anchor in anchor_list]

        # concatenate each level
        cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(
                cls_score.size(0), -1, self.num_classes)
            for cls_score in cls_scores
        ]
        bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(
                bbox_pred.size(0), -1, self.box_code_size)
            for bbox_pred in bbox_preds
        ]
        dir_cls_preds = [
            dir_cls_pred.permute(0, 2, 3,
                                 1).reshape(dir_cls_pred.size(0), -1, 2)
            for dir_cls_pred in dir_cls_preds
        ]

        cls_scores = torch.cat(cls_scores, dim=1)
        bbox_preds = torch.cat(bbox_preds, dim=1)
        dir_cls_preds = torch.cat(dir_cls_preds, dim=1)

        cls_prob = torch.sigmoid(cls_scores)
        box_prob = []
        num_pos = 0
        positive_losses = []
        vel_losses = []
        num_vel_valid = 0
        # ipdb.set_trace()
        for batch_i, (anchors_, gt_labels_, gt_bboxes_, cls_prob_, bbox_preds_,
                      dir_cls_preds_) in enumerate(
                          zip(anchors, gt_labels, gt_bboxes, cls_prob,
                              bbox_preds, dir_cls_preds)):

            # Track per-GT score weights through _drop_ignored_gt if enabled
            sw_ = None
            if (self.use_gt_score_weight and gt_score_weights is not None
                    and batch_i < len(gt_score_weights)
                    and gt_score_weights[batch_i] is not None):
                sw_ = gt_score_weights[batch_i].to(
                    device=anchors_.device, dtype=cls_prob_.dtype).reshape(-1)
                if len(sw_) != len(gt_labels_):
                    sw_ = None
            if self.ignored_labels and gt_labels_.numel() > 0:
                keep_gt = torch.ones(
                    gt_labels_.shape[0],
                    dtype=torch.bool,
                    device=gt_labels_.device)
                for ign_l in self.ignored_labels:
                    keep_gt &= gt_labels_ != ign_l
                if not bool(keep_gt.all()):
                    gt_bboxes_ = gt_bboxes_[keep_gt.cpu()]
                    gt_labels_ = gt_labels_[keep_gt]
                    if sw_ is not None:
                        sw_ = sw_[keep_gt]
            if gt_labels_.numel() == 0:
                box_prob.append(
                    cls_prob_.new_zeros(anchors_.size(0), self.num_classes))
                continue

            gt_bboxes_ = gt_bboxes_.tensor.to(anchors_.device)
            sample_is_pseudo = False
            if is_pseudo is not None and batch_i < len(is_pseudo):
                v_p = is_pseudo[batch_i]
                sample_is_pseudo = bool(v_p.item() if torch.is_tensor(v_p) else v_p)

            with torch.no_grad():
                # box_localization: a_{j}^{loc}, shape: [j, 4]
                pred_boxes = self.bbox_coder.decode(anchors_, bbox_preds_)

                # object_box_iou: IoU_{ij}^{loc}, shape: [i, j]
                # gt_bboxes_: [8, 9] pred_boxes: [320000, 9]
                object_box_iou = bbox_overlaps_nearest_3d(gt_bboxes_, pred_boxes)

                # object_box_prob: P{a_{j} -> b_{i}}, shape: [i, j]
                t1 = self.bbox_thr
                t2 = object_box_iou.max(
                    dim=1, keepdim=True).values.clamp(min=t1 + 1e-9)
                object_box_prob = ((object_box_iou - t1) / (t2 - t1)).clamp(
                    min=0, max=1)

                # object_cls_box_prob: P{a_{j} -> b_{i}}, shape: [i, c, j]
                num_obj = gt_labels_.size(0)
                indices = torch.stack(
                    [torch.arange(num_obj).type_as(gt_labels_), gt_labels_],
                    dim=0)

                object_cls_box_prob = torch.sparse_coo_tensor(
                    indices, object_box_prob)

                # image_box_iou: P{a_{j} \in A_{+}}, shape: [c, j]
                """
                from "start" to "end" implement:
                image_box_iou = torch.sparse.max(object_cls_box_prob,
                                                 dim=0).t()

                """
                # start
                box_cls_prob = torch.sparse.sum(
                    object_cls_box_prob, dim=0).to_dense()

                indices = torch.nonzero(box_cls_prob, as_tuple=False).t_()
                if indices.numel() == 0:
                    image_box_prob = torch.zeros(
                        anchors_.size(0),
                        self.num_classes).type_as(object_box_prob)
                else:
                    nonzero_box_prob = torch.where(
                        (gt_labels_.unsqueeze(dim=-1) == indices[0]),
                        object_box_prob[:, indices[1]],
                        torch.tensor(
                            [0]).type_as(object_box_prob)).max(dim=0).values

                    # upmap to shape [j, c]
                    image_box_prob = torch.sparse_coo_tensor(
                        indices.flip([0]),
                        nonzero_box_prob,
                        size=(anchors_.size(0), self.num_classes)).to_dense()
                # end
                box_prob.append(image_box_prob)

            # construct bags for objects
            match_quality_matrix = bbox_overlaps_nearest_3d(
                gt_bboxes_, anchors_)
            _, matched = torch.topk(
                match_quality_matrix,
                self.pre_anchor_topk,
                dim=1,
                sorted=False)
            del match_quality_matrix

            # matched_cls_prob: P_{ij}^{cls}
            matched_cls_prob = torch.gather(
                cls_prob_[matched], 2,
                gt_labels_.view(-1, 1, 1).repeat(1, self.pre_anchor_topk,
                                                 1)).squeeze(2)

            # matched_box_prob: P_{ij}^{loc}
            matched_anchors = anchors_[matched]
            matched_object_targets = self.bbox_coder.encode(
                matched_anchors,
                gt_bboxes_.unsqueeze(dim=1).expand_as(matched_anchors))

            # direction classification loss
            loss_dir = None
            if self.use_direction_classifier:
                # also calculate direction prob: P_{ij}^{dir}
                matched_dir_targets = get_direction_target(
                    matched_anchors,
                    matched_object_targets,
                    self.dir_offset,
                    one_hot=False)
                loss_dir = self.loss_dir(
                    dir_cls_preds_[matched].transpose(-2, -1),
                    matched_dir_targets,
                    reduction_override='none')

            # generate bbox weights
            if self.diff_rad_by_sin:
                pos_preds, matched_object_targets = \
                    self.add_sin_difference(
                        bbox_preds_[matched], matched_object_targets)
            bbox_weights = matched_anchors.new_ones(matched_anchors.size())
            # Use pop is not right, check performance
            code_weight = self.train_cfg.get('code_weight', None)
            if code_weight:
                bbox_weights = bbox_weights * bbox_weights.new_tensor(
                    code_weight)
            # Mask out invalid velocity targets (encoded as NaN) so boxes
            # without valid ground-truth velocity contribute zero gradient.
            vel_finite_box = None
            if matched_object_targets.shape[-1] >= 9:
                vel_finite = torch.isfinite(matched_object_targets[..., 7:9])
                vel_finite_box = vel_finite.all(dim=-1)  # [num_gt, topk]
                if not bool(vel_finite.all()):
                    bbox_weights = bbox_weights.clone()
                    bbox_weights[..., 7:9] = bbox_weights[..., 7:9] * vel_finite.to(
                        bbox_weights.dtype)
                    matched_object_targets = matched_object_targets.clone()
                    matched_object_targets[..., 7:9] = torch.where(
                        vel_finite,
                        matched_object_targets[..., 7:9],
                        torch.zeros_like(matched_object_targets[..., 7:9]),
                    )
            loss_bbox = self.loss_bbox(
                pos_preds,
                matched_object_targets,
                bbox_weights,
                reduction_override='none').sum(-1)

            if loss_dir is not None:
                loss_bbox += loss_dir
            matched_box_prob = torch.exp(-loss_bbox)

            # Decoupled bag-weighted velocity regression loss: uses detached
            # FreeAnchor bag weights so large initial velocity residuals never
            # corrupt positive anchor bag matching or 3D localization.
            if self.vel_loss_weight > 0 and matched_object_targets.shape[-1] >= 9:
                gt_vel_ok = vel_finite_box[:, 0]
                if bool(gt_vel_ok.any()):
                    matched_prob_det = (matched_cls_prob * matched_box_prob).detach()
                    bag_w = 1.0 / torch.clamp(1.0 - matched_prob_det, 1e-12, None)
                    bag_w = bag_w / bag_w.sum(dim=1, keepdim=True)
                    vel_err = F.smooth_l1_loss(
                        pos_preds[..., 7:9],
                        matched_object_targets[..., 7:9],
                        beta=self.vel_loss_beta,
                        reduction='none',
                    ).sum(dim=-1)  # [num_gt, topk]
                    box_vel_loss = (bag_w * vel_err).sum(dim=1)  # [num_gt]
                    v_scale = self.pseudo_vel_weight if sample_is_pseudo else 1.0
                    vel_losses.append(box_vel_loss[gt_vel_ok] * v_scale)
                    num_vel_valid += int(gt_vel_ok.sum().item())

            # positive_losses: {-log( Mean-max(P_{ij}^{cls} * P_{ij}^{loc}) )}
            num_pos += len(gt_bboxes_)
            pos_l = self.positive_bag_loss(matched_cls_prob, matched_box_prob)
            if sw_ is not None:
                pos_l = pos_l * sw_
            positive_losses.append(pos_l)

        if positive_losses:
            positive_loss = torch.cat(positive_losses).sum() / max(1, num_pos)
        else:
            positive_loss = cls_scores.sum() * 0

        # box_prob: P{a_{j} \in A_{+}}
        box_prob = torch.stack(box_prob, dim=0)

        # negative_loss:
        # \sum_{j}{ FL((1 - P{a_{j} \in A_{+}}) * (1 - P_{j}^{bg})) } / n||B||
        negative_bag = self.negative_bag_loss(cls_prob, box_prob)

        # Step 4 Ignore-Mask on negative_bag:
        # (a) Gray-zone uncertain pseudo detections (gt_bboxes_ignore) -> never punish as BG
        # (b) Far-range pseudo blind zone (x >= pseudo_ignore_x_min) -> never punish as BG
        if gt_bboxes_ignore is not None or self.pseudo_ignore_x_min is not None:
            neg_valid_mask = negative_bag.new_ones(
                negative_bag.shape[0], negative_bag.shape[1], 1)
            for batch_i in range(negative_bag.shape[0]):
                anc_xy = anchors[batch_i][:, :2]  # [num_anchors, 2]
                if (gt_bboxes_ignore is not None
                        and batch_i < len(gt_bboxes_ignore)
                        and gt_bboxes_ignore[batch_i] is not None):
                    ign_b = gt_bboxes_ignore[batch_i]
                    if hasattr(ign_b, 'tensor'):
                        ign_b = ign_b.tensor
                    ign_b = ign_b.to(device=anc_xy.device, dtype=anc_xy.dtype)
                    if ign_b.ndim == 2 and ign_b.shape[0] > 0:
                        ign_xy = ign_b[:, :2]  # [M, 2]
                        # Per-box radius: max(ignore_radius_m, 0.5 * diag(l, w))
                        if ign_b.shape[1] >= 5:
                            ign_rad = torch.clamp(
                                0.5 * torch.hypot(ign_b[:, 3], ign_b[:, 4]),
                                min=self.ignore_radius_m,
                            )
                        else:
                            ign_rad = ign_xy.new_full(
                                (ign_xy.shape[0],), self.ignore_radius_m)
                        # Chunked distance check to stay memory-light
                        hit = torch.zeros(
                            anc_xy.shape[0], dtype=torch.bool, device=anc_xy.device)
                        for s_i in range(0, ign_xy.shape[0], 64):
                            dmat = torch.cdist(
                                anc_xy, ign_xy[s_i:s_i + 64], p=2)
                            hit |= (dmat <= ign_rad[s_i:s_i + 64][None, :]).any(dim=1)
                        neg_valid_mask[batch_i, hit, 0] = 0.0
                if self.pseudo_ignore_x_min is not None and is_pseudo is not None and batch_i < len(is_pseudo):
                    v_p = is_pseudo[batch_i]
                    if bool(v_p.item() if torch.is_tensor(v_p) else v_p):
                        far_hit = anc_xy[:, 0] >= self.pseudo_ignore_x_min
                        neg_valid_mask[batch_i, far_hit, 0] = 0.0
            negative_bag = negative_bag * neg_valid_mask

        if self.ignored_labels:
            cls_mask = negative_bag.new_ones(negative_bag.shape[-1])
            cls_mask[self.ignored_labels] = 0
            negative_bag = negative_bag * cls_mask
        negative_loss = negative_bag.sum() / max(
            1, num_pos * self.pre_anchor_topk)

        # print(f'rank {get_dist_info()[0]} pos: {positive_loss}, neg: {negative_loss}')
        losses = {
            'positive_bag_loss': positive_loss * self.pos_loss_weight,
            'negative_bag_loss': negative_loss * self.neg_loss_weight
        }
        if self.vel_loss_weight > 0:
            if vel_losses:
                vel_loss = torch.cat(vel_losses).sum() / max(1, num_vel_valid)
            else:
                vel_loss = bbox_preds.sum() * 0.0
            losses['vel_loss'] = vel_loss * self.vel_loss_weight
        return losses

    def positive_bag_loss(self, matched_cls_prob, matched_box_prob):
        """Generate positive bag loss.

        Args:
            matched_cls_prob (torch.Tensor): Classification probability
                of matched positive samples.
            matched_box_prob (torch.Tensor): Bounding box probability
                of matched positive samples.

        Returns:
            torch.Tensor: Loss of positive samples.
        """
        matched_prob = matched_cls_prob * matched_box_prob
        if torch.isnan(matched_prob).any():
            print(f"positive matched_prob is nan")
        if torch.isnan(matched_box_prob).any():
            print(f"positive matched_box_prob is nan")
            
        weight = 1 / torch.clamp(1 - matched_prob, 1e-12, None)
        weight /= weight.sum(dim=1).unsqueeze(dim=-1)
        bag_prob = (weight * matched_prob).sum(dim=1)
        bag_prob = bag_prob.clamp(0, 1)  # to avoid bug of BCE, check

        return self.alpha * F.binary_cross_entropy(
            bag_prob, torch.ones_like(bag_prob), reduction='none')

    def negative_bag_loss(self, cls_prob, box_prob):
        """Generate negative bag loss.

        Args:
            cls_prob (torch.Tensor): Classification probability
                of negative samples.
            box_prob (torch.Tensor): Bounding box probability
                of negative samples.

        Returns:
            torch.Tensor: Loss of negative samples.
        """
        if torch.isnan(cls_prob).any():
            print(f"neg cls_prob is nan")
        if torch.isnan(box_prob).any():
            print(f"neg box_prob is nan")
            box_prob = torch.nan_to_num(box_prob, nan=0.0)
        prob = cls_prob * (1 - box_prob)
        prob = prob.clamp(0, 1)  # to avoid bug of BCE, check

        negative_bag_loss = prob**self.gamma * F.binary_cross_entropy(
            prob, torch.zeros_like(prob), reduction='none')

        return (1 - self.alpha) * negative_bag_loss

    def _drop_ignored_gt(self, gt_bboxes, gt_labels):
        """Drop GT boxes whose class is in ``ignored_labels``.

        The class stays in the head (same ``num_classes`` and label ids).
        Those boxes are not positives, and the matching cls channel is
        masked out of the negative bag so it is not trained as background.
        """
        if not self.ignored_labels or gt_labels.numel() == 0:
            return gt_bboxes, gt_labels
        keep = torch.ones(
            gt_labels.shape[0], dtype=torch.bool, device=gt_labels.device)
        for label in self.ignored_labels:
            keep &= gt_labels != label
        if bool(keep.all()):
            return gt_bboxes, gt_labels
        # Boxes stay on CPU until later; labels may already be on GPU.
        return gt_bboxes[keep.to(gt_bboxes.tensor.device)], gt_labels[keep]
