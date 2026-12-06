"""Released TreeFinder BCE + Dice objective for a fused binary logit map."""
import torch
from torch.nn import functional as F


def treefinder_loss(logits, target, valid, dice_weight: float = 1.0):
    if logits.shape != target.shape or logits.shape != valid.shape:
        raise ValueError(f'Loss shape mismatch: {logits.shape}, {target.shape}, {valid.shape}')
    valid = valid.to(logits.dtype)
    if valid.sum().item() == 0:
        raise ValueError('Batch has no valid pixels')
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction='none')
           * valid).sum() / valid.sum()
    # The released code masks predictions, flattens the entire batch, and
    # leaves invalid targets at zero. Keep that exact reduction here.
    probs = logits.sigmoid() * valid
    intersection = (probs * target).sum()
    dice = 1 - (intersection + 1e-6) / (probs.sum() + target.sum() + 1e-6)
    return bce + dice_weight * dice, {'bce': bce.detach(), 'dice': dice.detach()}
