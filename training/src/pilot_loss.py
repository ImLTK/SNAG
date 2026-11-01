"""Mask2Former loss with TreeFinder validity-aware point sampling.

Architecture source: Kiến trúc chi tiết DG cây chết v2, §12.1–12.2,
pp.43–44. Assignment, sampler, and three loss modules are the exact
configured MMDetection objects. The user approved replacing both upstream
uniform point samplers with valid-pixel-only samplers for label 255.
"""

from __future__ import annotations

import torch


# Proposal PDF §12.2, physical page 44: component weights inside the fixed
# Mask2Former objective. Its outer coefficient is 1.0; GradNorm never changes it.
M2F_FIXED_COEFFICIENT = 1.0
M2F_COMPONENT_COEFFICIENTS = {"cls": 2.0, "mask": 5.0, "dice": 5.0}
# Proposal PDF section 12.1, physical page 43; also appendix A, page 48.
FIXED_AUXILIARY_COEFFICIENTS = {"ref": 1.0, "mim": 1.0, "proto": 0.1}
FIXED_LOSS_STRATEGY = "proposal_fixed_v1"
HYBRID_GRADNORM_STRATEGY = "fixed_m2f_gradnorm_auxiliary_v1"


def valid_point_coords(valid: torch.Tensor, count: int) -> torch.Tensor:
    """Sample centers of valid pixels in normalized xy coordinates."""
    if valid.ndim != 2:
        raise ValueError("Expected a single H×W validity mask")
    positions = valid.nonzero(as_tuple=False)
    if positions.numel() == 0:
        raise ValueError("TreeFinder image has no valid pixels")
    chosen = positions[torch.randint(len(positions), (count,), device=valid.device)]
    height, width = valid.shape
    return torch.stack(((chosen[:, 1] + 0.5) / width,
                        (chosen[:, 0] + 0.5) / height), dim=-1).float()


def valid_uncertain_coords(mask_logits, valid, count, oversample=3.0,
                           important_ratio=0.75):
    """MMDetection uncertainty rule, restricted to valid pixel centers."""
    from mmcv.ops import point_sample

    candidates = max(count, int(count * oversample))
    important = int(count * important_ratio)
    random_count = count - important
    result = []
    with torch.no_grad():
        for pred, valid_image in zip(mask_logits, valid):
            coords = valid_point_coords(valid_image, candidates)
            uncertainty = -point_sample(
                pred[None, None].float(), coords[None]).flatten().abs()
            top = uncertainty.topk(important).indices
            picked = coords[top]
            if random_count:
                picked = torch.cat([picked,
                                    valid_point_coords(valid_image, random_count)])
            result.append(picked)
    return torch.stack(result)


def _single_layer(head, cls_scores, mask_preds, labels):
    """Upstream MMDetection matching/loss, with validity-aware coordinates."""
    from mmcv.ops import point_sample
    from mmengine.structures import InstanceData
    from mmdet.utils import reduce_mean

    batch_targets = []
    positive_masks = []
    positive_valid = []
    class_targets = []
    active_cls_scores = []
    num_positive = 0
    for image_index, semantic in enumerate(labels):
        valid = semantic != 255
        # A released tile can be entirely no-data, and a valid sliver can be
        # cropped away by the documented random-scale augmentation. Ignored
        # pixels must contribute no class, assignment, mask, or dice loss.
        if not valid.any():
            continue
        present = torch.unique(semantic[valid])
        gt_masks = torch.stack([semantic == cls for cls in present]) if len(present) \
            else semantic.new_zeros((0, *semantic.shape), dtype=torch.bool)
        gt = InstanceData(labels=present.long(), masks=gt_masks.long())
        cls = cls_scores[image_index]
        active_cls_scores.append(cls)
        mask = mask_preds[image_index]
        coords = valid_point_coords(valid, head.num_points)
        pred_points = point_sample(
            mask[:, None].float(), coords[None].expand(mask.shape[0], -1, -1))[:, 0]
        target_points = point_sample(
            gt_masks[:, None].float(),
            coords[None].expand(len(present), -1, -1))[:, 0]
        sampled_gt = InstanceData(labels=present.long(), masks=target_points)
        sampled_pred = InstanceData(scores=cls.float(), masks=pred_points)
        meta = {"img_shape": tuple(semantic.shape), "pad_shape": tuple(semantic.shape)}
        assignment = head.assigner.assign(
            pred_instances=sampled_pred, gt_instances=sampled_gt,
            img_meta=meta)
        sampling = head.sampler.sample(
            assign_result=assignment,
            pred_instances=InstanceData(scores=cls, masks=mask),
            gt_instances=gt)
        class_target = semantic.new_full((head.num_queries,), head.num_classes)
        class_target[sampling.pos_inds] = present[sampling.pos_assigned_gt_inds]
        class_targets.append(class_target)
        num_positive += len(sampling.pos_inds)
        if len(sampling.pos_inds):
            positive_masks.append(mask[sampling.pos_inds])
            batch_targets.append(gt_masks[sampling.pos_assigned_gt_inds])
            positive_valid.extend([valid] * len(sampling.pos_inds))

    if not class_targets:
        zero = (cls_scores.sum() + mask_preds.sum()) * 0
        return zero, zero, zero

    classes = torch.stack(class_targets).flatten()
    cls_flat = torch.stack(active_cls_scores).flatten(0, 1)
    class_weight = cls_flat.new_tensor(head.class_weight)
    cls_loss = head.loss_cls(
        cls_flat, classes, torch.ones_like(classes),
        avg_factor=class_weight[classes].sum())
    if not positive_masks:
        zero = mask_preds.sum() * 0
        return cls_loss, zero, zero

    pos_preds = torch.cat(positive_masks)
    pos_targets = torch.cat(batch_targets)
    coords = valid_uncertain_coords(
        pos_preds, positive_valid, head.num_points,
        head.oversample_ratio, head.importance_sample_ratio)
    point_targets = point_sample(pos_targets[:, None].float(), coords)[:, 0]
    point_preds = point_sample(pos_preds[:, None].float(), coords)[:, 0]
    avg_factor = reduce_mean(cls_flat.new_tensor([num_positive])).clamp_min(1)
    dice_loss = head.loss_dice(point_preds, point_targets,
                               avg_factor=avg_factor)
    mask_loss = head.loss_mask(
        point_preds.flatten(), point_targets.flatten(),
        avg_factor=avg_factor * head.num_points)
    return cls_loss, mask_loss, dice_loss


def mask2former_loss(head, cls_predictions, mask_predictions, labels):
    if len(cls_predictions) != 10 or len(mask_predictions) != 10:
        raise AssertionError("Expected initial prediction plus nine decoder layers")
    sums = None
    detail = {}
    for layer, (cls, mask) in enumerate(zip(cls_predictions, mask_predictions)):
        components = _single_layer(head, cls, mask, labels)
        detail[f"m2f/layer_{layer}_cls"] = components[0]
        detail[f"m2f/layer_{layer}_mask"] = components[1]
        detail[f"m2f/layer_{layer}_dice"] = components[2]
        sums = list(components) if sums is None else [a + b for a, b in zip(sums, components)]
    detail["m2f/cls"] = sums[0]
    detail["m2f/mask"] = sums[1]
    detail["m2f/dice"] = sums[2]
    detail["m2f/total"] = sum(sums)
    return detail
