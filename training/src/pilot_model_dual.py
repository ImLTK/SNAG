"""Full TreeFinder DG model assembled from the architecture PDF and named code."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from pilot_components import (BoundaryRefine, Injector, LoRAReins, MIMHead,
                              SkipProj, SpectralEncoder, block_mask)


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §1–11, pp.7–43,
# Appendix C.1 pp.49–50. DINO block/head implementations and configuration
# come from the explicitly named CrossEarth and MMseg/MMdet sources.
class TreeFinderDGModel(nn.Module):
    def __init__(self, converted_dino_state, upstream_model_config,
                 gradient_checkpointing=True):
        super().__init__()
        from CrossEarth.models.backbones.dino_v2 import DinoVisionTransformer
        from CrossEarth.models.heads.rein_mask2former import ReinMask2FormerHead  # noqa: F401
        from mmseg.registry import MODELS

        self.backbone = DinoVisionTransformer(
            img_size=512, patch_size=16, in_chans=3, embed_dim=1024,
            depth=24, num_heads=16, mlp_ratio=4, ffn_layer="mlp",
            init_values=1e-5, block_chunks=0, qkv_bias=True,
            proj_bias=True, ffn_bias=True, out_indices=[7, 11, 15, 23],
            init_cfg=None,
        )
        load = self.backbone.load_state_dict(converted_dino_state, strict=True)
        assert not load.missing_keys and not load.unexpected_keys
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.reins = LoRAReins()
        self.spectral = SpectralEncoder()
        self.injectors = nn.ModuleList([Injector() for _ in range(4)])
        self.skip = SkipProj()
        head_config = copy.deepcopy(upstream_model_config["decode_head"])
        head_config["num_classes"] = 2
        head_config["loss_cls"]["class_weight"] = [1., 1., 0.1]
        self.decode_head = MODELS.build(head_config)
        self.decode_head.init_weights()
        self.refine = BoundaryRefine()
        self.mim_head = MIMHead()
        self.gradient_checkpointing = gradient_checkpointing
        self._last_mask_features = None

        # DataParallel replicas must capture their own features. A closure
        # over `self` would write GPU 1's tensor into the GPU 0 model.
        def capture_pixel_features(module, _inputs, outputs):
            module._last_mask_features = outputs[0]

        self._pixel_hook = self.decode_head.pixel_decoder.register_forward_hook(
            capture_pixel_features)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        assert not self.backbone.training
        return self

    def _run_block(self, block, tokens):
        if self.training and self.gradient_checkpointing:
            return checkpoint(block, tokens, use_reentrant=False)
        return block(tokens)

    def _vit_features(self, rgb, q=None, token_mask=None, use_injectors=True):
        assert rgb.shape[1:] == (3, 512, 512)
        if use_injectors:
            assert q is not None and q.shape[1:] == (1024, 1024)
        tokens = self.backbone.prepare_tokens_with_masks(rgb, token_mask)
        outputs = []
        injector_index = 0
        for block_index, block in enumerate(self.backbone.blocks):
            tokens = self._run_block(block, tokens)
            tokens = self.reins(tokens, block_index)
            if block_index in (7, 11, 15, 23):
                if use_injectors:
                    tokens = self.injectors[injector_index](tokens, q)
                feature = tokens[:, 1:].transpose(1, 2).reshape(
                    rgb.shape[0], 1024, 32, 32)
                outputs.append(feature)
                injector_index += 1
        assert len(outputs) == 4
        return outputs

    def _pyramid(self, outputs, c2):
        features = list(outputs)
        for index, side in ((0, 128), (1, 64), (3, 16)):
            features[index] = F.interpolate(
                features[index], size=(side, side), mode="bilinear",
                align_corners=False)
        features[0] = features[0] + self.skip(c2)
        assert [x.shape[1:] for x in features] == [
            (1024, 128, 128), (1024, 64, 64),
            (1024, 32, 32), (1024, 16, 16)]
        return features

    @staticmethod
    def _samples(labels):
        from mmseg.structures import SegDataSample
        from mmengine.structures import PixelData
        samples = []
        for label in labels:
            sample = SegDataSample(metainfo={"img_shape": (512, 512),
                                              "pad_shape": (512, 512),
                                              "ori_shape": (512, 512)})
            sample.gt_sem_seg = PixelData(data=label[None])
            samples.append(sample)
        return samples

    def forward_main(self, rgb, spec, labels=None):
        assert rgb.shape[0] == spec.shape[0]
        q, c1, c2 = self.spectral(spec)
        outputs = self._vit_features(rgb, q=q, use_injectors=True)
        pyramid = self._pyramid(outputs, c2)
        queries = self.reins.linked_queries()
        if labels is None:
            labels = torch.zeros(rgb.shape[0], 512, 512,
                                 dtype=torch.long, device=rgb.device)
        samples = self._samples(labels)
        cls_predictions, mask_predictions = self.decode_head(
            (pyramid, queries), samples)
        cls_prob = F.softmax(cls_predictions[-1], dim=-1)[..., :-1]
        mask_prob = mask_predictions[-1].sigmoid()
        semantic_score = torch.einsum("bqc,bqhw->bchw", cls_prob, mask_prob)
        refined_logits = self.refine(semantic_score, c1)
        mask_features = self.decode_head.pixel_decoder._last_mask_features
        assert mask_features is not None
        return {
            "cls_predictions": cls_predictions,
            "mask_predictions": mask_predictions,
            "refined_logits": refined_logits,
            "mask_features": mask_features,
        }

    def forward_mim(self, rgb):
        token_mask, pixel_mask = block_mask(rgb.shape[0], rgb.device)
        outputs = self._vit_features(rgb, token_mask=token_mask,
                                     use_injectors=False)
        reconstruction = self.mim_head(outputs)
        return reconstruction, pixel_mask

    def forward(self, rgb, spec=None, labels=None, task="main"):
        if task == "main":
            return self.forward_main(rgb, spec, labels)
        if task == "mim":
            return self.forward_mim(rgb)
        raise ValueError(f"Unknown TreeFinder forward task: {task}")
