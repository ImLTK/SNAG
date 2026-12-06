"""DINOv2-L/16 feature pyramid with TreeFinder's released Mask2Former head.

The released TreeFinder code uses Hugging Face's ADE20K Swin-T Mask2Former,
then applies BCE + Dice to a single fused logit map. It does not invoke the
library's Hungarian matching loss. This module preserves that released path;
the replacement of Swin with frozen DINOv2-L/16 (converted from official
DINOv2 ViT-L/14 via bicubic patch and positional-embedding resampling, matching
SNAG/CrossEarth) is the architectural intervention.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Model, Mask2FormerForUniversalSegmentation
from types import SimpleNamespace


def register_module_list_aliases(root: nn.Module) -> None:
    """Make Hugging Face's plain-list module aliases safe for DataParallel.

    Some Mask2Former modules register children by numeric/adapter names but
    iterate over separate Python lists in forward(). DataParallel replicates
    registered children, while those plain lists still point to GPU 0 modules.
    Converting the lists to ModuleLists keeps the same objects and operations.
    """
    for module in tuple(root.modules()):
        for name, value in tuple(vars(module).items()):
            if isinstance(value, list) and value and all(isinstance(item, nn.Module) for item in value):
                setattr(module, name, nn.ModuleList(value))


def convert_dinov2_vitl14_to_vitl16(dino: nn.Module) -> None:
    """Convert an official DINOv2 ViT-L/14 model in-place to ViT-L/16 (512 grid).

    Matches SNAG/CrossEarth conversion (`convert_dinov2_large_512x512`):
    - Bicubically resamples patch projection weights from (1024, 3, 14, 14) to
      (1024, 3, 16, 16) with stride 16.
    - Bicubically resamples spatial position embeddings from 37x37 to 32x32
      while retaining the CLS position embedding (1, 1370, 1024) -> (1, 1025, 1024).
    - Updates config and embedding metadata so Hugging Face's
      `interpolate_pos_encoding` computes grids with patch_size=16 at any
      divisible input resolution (e.g., 224 -> 14x14, 512 -> 32x32).
    """
    cfg = dino.config
    if cfg.patch_size != 14 or cfg.hidden_size != 1024 or cfg.num_hidden_layers != 24:
        raise ValueError(
            "Expected official DINOv2 ViT-L/14 checkpoint "
            f"(patch_size=14, hidden_size=1024, layers=24), got "
            f"(patch_size={cfg.patch_size}, hidden_size={cfg.hidden_size}, "
            f"layers={cfg.num_hidden_layers})"
        )

    patch_embeddings = dino.embeddings.patch_embeddings
    old_proj = patch_embeddings.projection
    if tuple(old_proj.weight.shape) != (1024, 3, 14, 14):
        raise ValueError(
            f"Expected (1024, 3, 14, 14) patch projection weight, got {tuple(old_proj.weight.shape)}"
        )

    new_proj = nn.Conv2d(
        old_proj.in_channels,
        old_proj.out_channels,
        kernel_size=(16, 16),
        stride=(16, 16),
        bias=old_proj.bias is not None,
    )
    with torch.no_grad():
        resized_weight = F.interpolate(
            old_proj.weight.detach().float(),
            size=(16, 16),
            mode="bicubic",
            align_corners=False,
        ).to(dtype=old_proj.weight.dtype, device=old_proj.weight.device)
        new_proj.weight.copy_(resized_weight)
        if old_proj.bias is not None:
            new_proj.bias.copy_(old_proj.bias.detach())
    patch_embeddings.projection = new_proj

    old_pos = dino.embeddings.position_embeddings
    if tuple(old_pos.shape) != (1, 1370, 1024):
        raise ValueError(
            f"Expected (1, 1370, 1024) position_embeddings, got {tuple(old_pos.shape)}"
        )
    with torch.no_grad():
        cls_pos = old_pos[:, :1].detach()
        patch_pos = (
            old_pos[:, 1:]
            .detach()
            .float()
            .reshape(1, 37, 37, 1024)
            .permute(0, 3, 1, 2)
        )
        patch_pos = (
            F.interpolate(
                patch_pos,
                size=(32, 32),
                mode="bicubic",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .reshape(1, 1024, 1024)
            .to(dtype=old_pos.dtype, device=old_pos.device)
        )
        new_pos = torch.cat((cls_pos, patch_pos), dim=1)
    dino.embeddings.position_embeddings = nn.Parameter(
        new_pos, requires_grad=old_pos.requires_grad
    )

    cfg.patch_size = 16
    cfg.image_size = 512
    dino.embeddings.patch_size = 16
    patch_embeddings.patch_size = (16, 16)
    patch_embeddings.image_size = (512, 512)
    patch_embeddings.num_patches = 32 * 32


class DinoPyramid(nn.Module):
    """Return Swin-compatible strides 4, 8, 16, 32 from DINOv2-L/16 patch tokens.

    At 224 px DINOv2-L/16's patch grid is 14x14 (stride 16). All four maps
    cover the entire 224x224 footprint; bilinear resampling gives the pixel
    decoder 56x56, 28x28, 14x14 and 7x7 maps without cropping.
    """

    channels = [96, 192, 384, 768]
    strides = [4, 8, 16, 32]

    def __init__(self, checkpoint: str = "facebook/dinov2-large",
                 layers: tuple[int, ...] = (8, 12, 16, 24),
                 revision: str = "main") -> None:
        super().__init__()
        if len(layers) != 4:
            raise ValueError("Exactly four DINO hidden-state layers are needed")
        if any(not (1 <= int(layer) <= 24) for layer in layers):
            raise ValueError(f"DINOv2-L hidden-state layers must be in 1..24, got {layers}")
        self.dino = Dinov2Model.from_pretrained(checkpoint, revision=revision)
        convert_dinov2_vitl14_to_vitl16(self.dino)
        self.layers = tuple(int(layer) for layer in layers)
        for parameter in self.dino.parameters():
            parameter.requires_grad_(False)
        self.dino.eval()
        self.projections = nn.ModuleList(
            nn.Conv2d(1024, channels, kernel_size=1)
            for channels in self.channels
        )
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        return self

    def forward(self, rgb: torch.Tensor) -> SimpleNamespace:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(f"Expected BCHW RGB, got {tuple(rgb.shape)}")
        height, width = rgb.shape[-2:]
        if height % 16 or width % 16 or height % 32 or width % 32:
            raise ValueError("Input height/width must be divisible by 16 and 32")
        normalized = (rgb - self.rgb_mean) / self.rgb_std
        with torch.no_grad():
            states = self.dino(normalized, output_hidden_states=True,
                               return_dict=True).hidden_states
        grid_h, grid_w = height // 16, width // 16
        maps = []
        for layer, stride, projection in zip(self.layers, self.strides, self.projections):
            tokens = states[layer]
            if tokens.shape[1] != grid_h * grid_w + 1:
                raise AssertionError(
                    f"Unexpected DINO token count {tokens.shape[1]} != {grid_h * grid_w + 1}; "
                    "CLS/register token or patch_size handling changed"
                )
            spatial = tokens[:, 1:].transpose(1, 2).reshape(rgb.shape[0], 1024, grid_h, grid_w)
            resized = F.interpolate(spatial, size=(height // stride, width // stride),
                                    mode="bilinear", align_corners=False)
            maps.append(projection(resized))
        return SimpleNamespace(feature_maps=tuple(maps))


class TreeFinderDinoMask2Former(nn.Module):
    def __init__(self, dino_checkpoint: str = "facebook/dinov2-large",
                 mask2former_checkpoint: str = "facebook/mask2former-swin-tiny-ade-semantic",
                 dino_revision: str = "main", mask2former_revision: str = "main",
                 dino_layers: tuple[int, ...] = (8, 12, 16, 24)) -> None:
        super().__init__()
        self.mask2former = Mask2FormerForUniversalSegmentation.from_pretrained(
            mask2former_checkpoint, revision=mask2former_revision)
        pyramid = DinoPyramid(dino_checkpoint, layers=dino_layers, revision=dino_revision)
        decoder = self.mask2former.model.pixel_level_module.decoder
        if list(decoder.feature_channels) != pyramid.channels:
            raise ValueError(f"Mask2Former decoder expects {decoder.feature_channels}, "
                             f"adapter provides {pyramid.channels}")
        self.mask2former.model.pixel_level_module.encoder = pyramid
        register_module_list_aliases(self.mask2former)
        # This is the released TreeFinder one-foreground-class predictor size.
        self.mask2former.class_predictor = nn.Linear(
            self.mask2former.class_predictor.in_features, 2)
        self.image_size = 224

    @property
    def pyramid(self) -> DinoPyramid:
        return self.mask2former.model.pixel_level_module.encoder

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("The configured TreeFinder benchmark uses 224x224 tiles")
        outputs = self.mask2former(pixel_values=rgb)
        classes = outputs.class_queries_logits[:, :, :-1]
        class_probs = classes.softmax(dim=-1)
        logits = torch.einsum("bqc,bqhw->bchw", class_probs,
                              outputs.masks_queries_logits)
        return F.interpolate(logits, size=(224, 224), mode="bilinear",
                             align_corners=False)


def raw_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def forward_model(model: nn.Module, rgb: torch.Tensor) -> torch.Tensor:
    # The attached SNAG notebook bypasses DataParallel for undersized eval
    # batches. Keep that behavior for the last batch of a TreeFinder split.
    if isinstance(model, nn.DataParallel) and len(rgb) < len(model.device_ids):
        return model.module(rgb)
    return model(rgb)
