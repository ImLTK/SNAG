"""Batch-wide prototype loss with only microbatch-sized feature tensors."""

import torch
import torch.nn.functional as F


def _class_sums(features, labels, domains):
    labels = F.interpolate(labels[:, None].float(), size=features.shape[-2:],
                           mode="nearest")[:, 0].long()
    normalized = F.normalize(features, dim=1)
    result = {}
    for domain in torch.unique(domains).tolist():
        if domain < 0:
            continue
        selected = domains == domain
        vectors = normalized[selected].permute(0, 2, 3, 1).reshape(-1, features.shape[1])
        classes = labels[selected].reshape(-1)
        result[domain] = (
            vectors[classes == 1].sum(0),
            vectors[classes == 0].sum(0),
            int((classes == 1).sum()),
            int((classes == 0).sum()),
        )
    return result


def prototype_summary(model, batch, micro_size, rng_state):
    """Collect detached per-domain sums, preserving each forward's RNG state."""
    sums, states = {}, []
    for start in range(0, len(batch["rgb"]), micro_size):
        micro = {key: value[start:start + micro_size] for key, value in batch.items()}
        states.append(rng_state())
        with torch.no_grad(), torch.autocast(
            device_type=micro["rgb"].device.type, dtype=torch.float16,
            enabled=micro["rgb"].is_cuda,
        ):
            features = model.forward_main(
                micro["rgb"], micro["spec"], micro["label"]
            )["mask_features"].float()
        for domain, (positive, negative, n_positive, n_negative) in _class_sums(
            features, micro["label"], micro["domain"]
        ).items():
            if domain not in sums:
                sums[domain] = [positive, negative, n_positive, n_negative]
            else:
                sums[domain][0] += positive
                sums[domain][1] += negative
                sums[domain][2] += n_positive
                sums[domain][3] += n_negative
        model._last_mask_features = None
        del features

    eligible = {domain: values for domain, values in sums.items()
                if values[2] >= 20 and values[3] >= 20}
    if len(eligible) < 2:
        return {"loss": torch.zeros((), device=batch["rgb"].device),
                "weights": {}, "states": states}

    variables = {domain: (values[0].detach().requires_grad_(),
                          values[1].detach().requires_grad_())
                 for domain, values in eligible.items()}
    positive = torch.stack([F.normalize(variables[domain][0] / values[2], dim=0)
                            for domain, values in eligible.items()])
    negative = torch.stack([F.normalize(variables[domain][1] / values[3], dim=0)
                            for domain, values in eligible.items()])
    other = ~torch.eye(len(eligible), dtype=torch.bool, device=positive.device)
    loss = (1 - positive @ positive.T)[other].mean()
    loss = loss + F.relu((positive * negative).sum(1) - 0.2).mean()
    inputs = [value for pair in variables.values() for value in pair]
    gradients = torch.autograd.grad(loss, inputs)
    weights = {domain: (gradients[2 * index].detach(),
                        gradients[2 * index + 1].detach())
               for index, domain in enumerate(eligible)}
    return {"loss": loss.detach(), "weights": weights, "states": states}


def prototype_micro_gradient(features, labels, domains, weights):
    """Differentiate the global loss through one detached feature microbatch."""
    if not weights:
        return torch.zeros_like(features, dtype=torch.float32)
    detached = features.detach().float().requires_grad_()
    local = _class_sums(detached, labels, domains)
    surrogate = sum(
        (local[domain][0] * pair[0]).sum()
        + (local[domain][1] * pair[1]).sum()
        for domain, pair in weights.items() if domain in local
    )
    if not isinstance(surrogate, torch.Tensor):
        return torch.zeros_like(detached)
    return torch.autograd.grad(surrogate, detached)[0].detach()
