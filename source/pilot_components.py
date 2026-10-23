"""Architecture components defined in the TreeFinder DG architecture PDF.

This module is a development source for notebook cells. It does not constitute
the complete pilot until the official DINOv2 and Mask2Former path is connected.
"""

from __future__ import annotations

import math
from functools import reduce
from operator import mul

import torch
from torch import nn
from torch.nn import functional as F


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §3.4–3.8, pp.16–18;
# verified against CrossEarth/models/backbones/reins.py, LoRAReins and Reins.
class LoRAReins(nn.Module):
    def __init__(self, num_layers=24, embed_dims=1024, patch_size=16,
                 query_dims=256, token_length=100, lora_dim=16,
                 scale_init=0.001):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dims = embed_dims
        self.token_length = token_length
        self.learnable_tokens_a = nn.Parameter(torch.empty(num_layers, token_length, lora_dim))
        self.learnable_tokens_b = nn.Parameter(torch.empty(num_layers, lora_dim, embed_dims))
        value = math.sqrt(6.0 / (3 * reduce(mul, (patch_size, patch_size), 1)
                                 + math.sqrt(embed_dims * lora_dim)))
        nn.init.uniform_(self.learnable_tokens_a, -value, value)
        nn.init.uniform_(self.learnable_tokens_b, -value, value)
        self.scale = nn.Parameter(torch.tensor(scale_init))
        self.mlp_token2feat = nn.Linear(embed_dims, embed_dims)
        self.mlp_delta_f = nn.Linear(embed_dims, embed_dims)
        nn.init.kaiming_uniform_(self.mlp_token2feat.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.mlp_delta_f.weight, a=math.sqrt(5))
        self.transform = nn.Linear(embed_dims, query_dims)
        self.merge = nn.Linear(query_dims * 3, query_dims)

    def get_tokens(self, layer):
        if layer == -1:
            return self.learnable_tokens_a @ self.learnable_tokens_b
        return self.learnable_tokens_a[layer] @ self.learnable_tokens_b[layer]

    def forward(self, z, layer):
        cls, feat = z[:, :1], z[:, 1:]
        tokens = self.get_tokens(layer)
        attn = F.softmax((feat @ tokens.T) * self.embed_dims ** -0.5, dim=-1)
        delta = attn[:, :, 1:] @ self.mlp_token2feat(tokens[1:])
        delta = self.mlp_delta_f(delta + feat)
        return torch.cat([cls, feat + self.scale * delta], dim=1)

    def linked_queries(self):
        tokens = self.transform(self.get_tokens(-1)).permute(1, 2, 0)
        pooled = torch.cat([
            F.max_pool1d(tokens, self.num_layers),
            F.avg_pool1d(tokens, self.num_layers),
            tokens[:, :, -1:],
        ], dim=-1)
        return self.merge(pooled.flatten(-2, -1))


def _spectral_block(cin, cout):
    groups = min(32, cout // 4)
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
        nn.GroupNorm(groups, cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False),
        nn.GroupNorm(groups, cout), nn.ReLU(inplace=True),
    )


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §4.2–4.6, pp.19–22.
class SpectralEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = _spectral_block(5, 64)
        self.e2 = _spectral_block(64, 128)
        self.e3 = _spectral_block(128, 256)
        self.q_head = nn.Sequential(
            nn.Conv2d(256, 512, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 1024, 1),
        )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        assert x.ndim == 4 and x.shape[1:] == (5, 512, 512)
        c1 = self.e1(x)
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        q = self.q_head(c3)
        assert c1.shape[1:] == (64, 256, 256)
        assert c2.shape[1:] == (128, 128, 128)
        assert c3.shape[1:] == (256, 64, 64)
        assert q.shape[1:] == (1024, 32, 32)
        return q.flatten(2).transpose(1, 2), c1, c2


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §5.2–5.7, pp.23–26.
class Injector(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_f = nn.LayerNorm(1024)
        self.norm_q = nn.LayerNorm(1024)
        self.fc1 = nn.Linear(2048, 256)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(256, 1024)
        self.gamma = nn.Parameter(torch.zeros(1024))

    def forward(self, z, q):
        assert z.shape[1:] == (1025, 1024) and q.shape[1:] == (1024, 1024)
        cls, feat = z[:, :1], z[:, 1:]
        h = torch.cat([self.norm_f(feat), self.norm_q(q)], dim=-1)
        update = self.fc2(self.act(self.fc1(h)))
        return torch.cat([cls, feat + self.gamma * update], dim=1)


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §6.2–6.5, pp.27–29.
class SkipProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(128, 1024, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, c2):
        assert c2.shape[1:] == (128, 128, 128)
        return self.proj(c2)


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §10.2–10.5, pp.37–39.
class BoundaryRefine(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(66, 64, 3, padding=1, bias=False),
            nn.GroupNorm(16, 64), nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(64, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, sem_score, c1):
        assert sem_score.shape[1:] == (2, 128, 128)
        assert c1.shape[1:] == (64, 256, 256)
        s = F.interpolate(sem_score, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        base = torch.log(s.clamp_min(1e-6))
        probability = s / (s.sum(1, keepdim=True) + 1e-6)
        return base + self.out(self.body(torch.cat([probability, c1], dim=1)))


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §11.3–11.6, pp.41–43.
class MIMHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1024, 256, 3, padding=rate, dilation=rate, bias=False),
                nn.GroupNorm(32, 256), nn.ReLU(inplace=True),
            ) for rate in (1, 6, 12, 18)
        ])
        self.linear = nn.Conv2d(1024, 1024, 1)
        self.shuffle = nn.PixelShuffle(16)

    def forward(self, outs):
        assert len(outs) == 4 and all(x.shape[1:] == (1024, 32, 32) for x in outs)
        x = torch.cat([branch(out) for branch, out in zip(self.branches, outs)], dim=1)
        return self.shuffle(self.linear(x))


def block_mask(batch_size, device):
    hidden = torch.rand(batch_size, 16, 16, device=device) < 0.7
    token = hidden.repeat_interleave(2, 1).repeat_interleave(2, 2)
    pixel = hidden.repeat_interleave(32, 1).repeat_interleave(32, 2)
    return token.flatten(1), pixel


def mim_loss(pred, target, pixel_mask, valid):
    weight = (pixel_mask & valid).unsqueeze(1).to(pred.dtype)
    if not weight.any():
        return pred.sum() * 0
    return ((pred - target).abs() * weight).sum() / (4 * weight.sum()).clamp_min(1)


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §12.3, p.44.
def refinement_loss(logits, label):
    logits = F.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False)
    valid = label != 255
    if not valid.any():
        return logits.sum() * 0
    ce = F.cross_entropy(logits, label, ignore_index=255, reduction="sum") / valid.sum()
    dead = torch.softmax(logits, dim=1)[:, 1]
    truth = (label == 1).to(dead.dtype)
    dead = dead * valid
    dice = 1 - (2 * (dead * truth).sum() + 1) / (dead.sum() + truth.sum() + 1)
    return ce + dice


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §12.5, pp.45–46.
def prototype_loss(mask_features, label, domains, n_min=20, margin=0.2):
    label = F.interpolate(label[:, None].float(), size=(128, 128), mode="nearest")[:, 0].long()
    feat = F.normalize(mask_features, dim=1)
    positive, negative = [], []
    for domain in torch.unique(domains):
        if int(domain) < 0:
            continue
        selected = domains == domain
        vectors = feat[selected].permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
        cls = label[selected].reshape(-1)
        if (cls == 1).sum() < n_min or (cls == 0).sum() < n_min:
            continue
        positive.append(F.normalize(vectors[cls == 1].mean(0), dim=0))
        negative.append(F.normalize(vectors[cls == 0].mean(0), dim=0))
    if len(positive) < 2:
        return feat.sum() * 0
    dead, background = torch.stack(positive), torch.stack(negative)
    count = len(positive)
    other = ~torch.eye(count, dtype=torch.bool, device=dead.device)
    align = (1 - dead @ dead.T)[other].mean()
    separate = F.relu((dead * background).sum(1) - margin).mean()
    return align + separate
