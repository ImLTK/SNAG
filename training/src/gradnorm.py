"""GradNorm for auxiliary objectives only; Mask2Former remains fixed."""

from __future__ import annotations

import torch
from torch import nn

from training_schedule import DEFAULT_PROTOTYPE_THRESHOLD


AUXILIARY_NAMES = ("ref", "mim", "proto")
AUXILIARY_COEFFICIENTS = {"ref": 1.0, "mim": 1.0, "proto": 0.1}
PROBE_REINS_LAYER = 7
GRADNORM_ALPHA = 1.5
GRADNORM_LEARNING_RATE = 0.025
WEIGHT_FLOOR = 1e-6
PROBE_LOSS_SCALE = 4096.0


class GradNorm(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(len(AUXILIARY_NAMES), device=device))
        self.register_buffer(
            "initial", torch.full((len(AUXILIARY_NAMES),), float("nan"), device=device)
        )
        self.register_buffer("proto_started", torch.tensor(False, device=device))
        self.optimizer = torch.optim.SGD(
            [self.weights], lr=GRADNORM_LEARNING_RATE
        )

    def update(
        self,
        scaled_losses,
        gradient_norms,
        step,
        raw_losses,
        proto_enabled=True,
        prototype_threshold=DEFAULT_PROTOTYPE_THRESHOLD,
        probe_diagnostics=None,
    ):
        """Update weights using coefficient-scaled auxiliary loss/norm values."""
        losses = torch.as_tensor(
            scaled_losses, device=self.weights.device, dtype=self.weights.dtype
        ).detach()
        norms = torch.as_tensor(
            gradient_norms, device=self.weights.device, dtype=self.weights.dtype
        ).detach()
        raw = torch.as_tensor(
            raw_losses, device=self.weights.device, dtype=self.weights.dtype
        ).detach()
        if losses.shape != self.weights.shape or norms.shape != self.weights.shape:
            raise ValueError("GradNorm requires ref, mim, and proto values only")
        if raw.shape != self.weights.shape:
            raise ValueError("Raw auxiliary losses must contain ref, mim, and proto")
        if not (torch.isfinite(losses).all() and torch.isfinite(raw).all()):
            raise FloatingPointError("GradNorm received a nonfinite loss")

        diagnostics = probe_diagnostics or {}
        probe_none = torch.tensor(
            [bool(diagnostics.get(name, {}).get("none", False))
             for name in AUXILIARY_NAMES], device=self.weights.device)
        probe_nonfinite = torch.tensor(
            [bool(diagnostics.get(name, {}).get("nonfinite", False))
             for name in AUXILIARY_NAMES], device=self.weights.device)

        proto_index = AUXILIARY_NAMES.index("proto")
        loss_valid = (losses > 0) & (raw > 0)
        loss_valid[proto_index] = bool(
            proto_enabled and step >= prototype_threshold
            and raw[proto_index] > 0 and losses[proto_index] > 0)
        probe_valid = (loss_valid & torch.isfinite(norms) & (norms > 0)
                       & ~probe_none & ~probe_nonfinite)
        proto_valid = bool(probe_valid[proto_index])
        if proto_valid and not self.proto_started:
            self.proto_started.fill_(True)

        indices = probe_valid.nonzero(as_tuple=False).flatten()
        fallback_indices = (loss_valid & ~probe_valid).nonzero(as_tuple=False).flatten()
        applied = torch.zeros_like(self.weights)

        # Preserve the most recent weight for an applicable task whose probe
        # failed. Freshly probed tasks share the remaining applicable-task
        # budget. Only if historical fallback weights exceed that budget are
        # they proportionally capped; stored history itself is left intact.
        target_sum = int(loss_valid.sum())
        normalization_capped = False
        with torch.no_grad():
            if len(fallback_indices):
                applied[fallback_indices] = self.weights[fallback_indices].clamp_min(WEIGHT_FLOOR)
            fallback_sum = float(applied.sum())
            minimum_fresh = len(indices) * WEIGHT_FLOOR
            if fallback_sum + minimum_fresh > target_sum and fallback_sum > 0:
                normalization_capped = True
                applied[fallback_indices] *= max(0.0, target_sum - minimum_fresh) / fallback_sum
            fresh_budget = target_sum - float(applied.sum())

        if len(indices):
            for index in indices.tolist():
                if torch.isnan(self.initial[index]):
                    self.initial[index] = losses[index]

            with torch.no_grad():
                selected_weights = self.weights[indices].clamp_min(WEIGHT_FLOOR)
                self.weights[indices] = selected_weights * (
                    fresh_budget / selected_weights.sum()
                )

            # A common scale leaves the GradNorm target unchanged while making
            # its SGD weight gradient representable when true norms are tiny.
            normalized_norms = norms[indices] / norms[indices].mean()
            weighted_norms = self.weights[indices] * normalized_norms
            relative_rates = losses[indices] / self.initial[indices]
            target_norms = (
                weighted_norms.detach().mean()
                * (relative_rates / relative_rates.mean()).pow(GRADNORM_ALPHA)
            ).detach()
            self.optimizer.zero_grad(set_to_none=True)
            (weighted_norms - target_norms).abs().sum().backward()
            self.optimizer.step()

            with torch.no_grad():
                selected_weights = self.weights[indices].clamp_min(WEIGHT_FLOOR)
                applied[indices] = selected_weights * (
                    fresh_budget / selected_weights.sum()
                )
                self.weights[indices] = applied[indices]

        applied_map = {
            name: float(applied[index].detach())
            for index, name in enumerate(AUXILIARY_NAMES)
        }
        stored_map = {
            name: float(self.weights[index].detach())
            for index, name in enumerate(AUXILIARY_NAMES)
        }
        scaled_loss_map = {
            name: float(losses[index])
            for index, name in enumerate(AUXILIARY_NAMES)
        }
        norm_map = {
            name: float(norms[index]) if torch.isfinite(norms[index]) else None
            for index, name in enumerate(AUXILIARY_NAMES)
        }
        raw_map = {
            name: float(raw[index])
            for index, name in enumerate(AUXILIARY_NAMES)
        }
        weighted_loss_map = {
            name: applied_map[name] * scaled_loss_map[name]
            for name in AUXILIARY_NAMES
        }
        return applied.detach(), {
            "raw_losses": raw_map,
            "scaled_losses": scaled_loss_map,
            "weights": stored_map.copy(),
            "stored_weights": stored_map,
            "applied_weights": applied_map,
            "gradient_norms": norm_map,
            "weighted_losses": weighted_loss_map,
            "active_tasks": [AUXILIARY_NAMES[index] for index in indices.tolist()],
            "applicable_tasks": [AUXILIARY_NAMES[index] for index in
                                 loss_valid.nonzero(as_tuple=False).flatten().tolist()],
            "active_weight_sum": float(applied.sum()),
            "mean_gradient_norm": (
                float(weighted_norms.detach().mean()) if len(indices) else 0.0
            ),
            "proto_active": bool(self.proto_started),
            "proto_valid": proto_valid,
            "task_loss_valid": {name: bool(loss_valid[index]) for index, name in enumerate(AUXILIARY_NAMES)},
            "probe_valid": {name: bool(probe_valid[index]) for index, name in enumerate(AUXILIARY_NAMES)},
            "probe_none": {name: bool(probe_none[index]) for index, name in enumerate(AUXILIARY_NAMES)},
            "probe_nonfinite": {name: bool(probe_nonfinite[index] or not torch.isfinite(norms[index]))
                                for index, name in enumerate(AUXILIARY_NAMES)},
            "probe_scaled_norm": {name: diagnostics.get(name, {}).get("scaled_norm")
                                  for name in AUXILIARY_NAMES},
            "probe_unscaled_norm": norm_map.copy(),
            "probe_true_zero": {name: bool(diagnostics.get(name, {}).get("true_zero", False))
                                for name in AUXILIARY_NAMES},
            "probe_cancelled": {name: bool(diagnostics.get(name, {}).get("cancelled", False))
                                for name in AUXILIARY_NAMES},
            "fallback_used": {name: bool(loss_valid[index] and not probe_valid[index])
                               for index, name in enumerate(AUXILIARY_NAMES)},
            "fresh_update": {name: bool(probe_valid[index])
                             for index, name in enumerate(AUXILIARY_NAMES)},
            "weight_source": {name: ("fresh" if probe_valid[index] else
                                     "fallback" if loss_valid[index] else "inapplicable")
                              for index, name in enumerate(AUXILIARY_NAMES)},
            "normalization_capped": normalization_capped,
            "probe_loss_scale": PROBE_LOSS_SCALE,
            "step": step,
        }


def shared_reins_gradients(loss, reins, layer_index=PROBE_REINS_LAYER,
                          probe_scale=PROBE_LOSS_SCALE, return_diagnostics=False):
    """Measure an auxiliary loss on the shared Reins tokens at a selected stage."""
    if not 0 <= layer_index < reins.learnable_tokens_a.shape[0]:
        raise ValueError(f"Invalid Reins probe layer: {layer_index}")
    if not 0 < probe_scale < float("inf"):
        raise ValueError("Probe loss scale must be positive and finite")
    params = (reins.learnable_tokens_a, reins.learnable_tokens_b)
    grads = torch.autograd.grad(
        loss * probe_scale, params, retain_graph=True, allow_unused=True
    )
    selected = [torch.zeros_like(parameter[layer_index], dtype=torch.float32)
                if gradient is None else gradient[layer_index].detach().float()
                for parameter, gradient in zip(params, grads)]
    finite = all(bool(torch.isfinite(gradient).all()) for gradient in selected)
    scaled_norm = (float(torch.linalg.vector_norm(
        torch.cat([gradient.flatten() for gradient in selected])))
                   if finite else None)
    unscaled = [gradient / probe_scale for gradient in selected]
    detail = {"none": any(gradient is None for gradient in grads),
              "nonfinite": not finite, "scaled_norm": scaled_norm,
              "unscaled_norm": scaled_norm / probe_scale if scaled_norm is not None else None,
              "true_zero": finite and scaled_norm == 0.0 and all(g is not None for g in grads)}
    return (unscaled, detail) if return_diagnostics else unscaled
