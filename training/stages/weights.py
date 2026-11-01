import torch.nn.functional as F
import hashlib
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
if RESUME_CHECKPOINT is not None:
    verify_checkpoint_digest(RESUME_CHECKPOINT)
    resume_payload = torch.load(RESUME_CHECKPOINT, map_location="cpu", weights_only=False)
    RESUME_EXECUTION = resume_payload.get('metadata',{}).get('execution')
    RESUME_SCHEDULE = resume_payload.get('metadata',{}).get('training_schedule')
    converted_dino = {name.removeprefix("backbone."): value
                      for name, value in resume_payload["model"].items()
                      if name.startswith("backbone.")}
    assert converted_dino["patch_embed.proj.weight"].shape == (1024, 3, 16, 16)
    assert converted_dino["pos_embed"].shape == (1, 1025, 1024)
    del resume_payload
else:
    if PRETRAINED_DINO_PATH is None:
        raw_dino = torch.hub.load_state_dict_from_url(
            DINO_URL, model_dir=SHARED_WEIGHT_ROOT,
            map_location="cpu", progress=True)
    else:
        raw_dino = torch.load(PRETRAINED_DINO_PATH, map_location="cpu", weights_only=False)
    assert raw_dino["patch_embed.proj.weight"].shape == (1024, 3, 14, 14)
    assert raw_dino["pos_embed"].shape == (1, 1370, 1024)
    converted_dino = dict(raw_dino)
    converted_dino["patch_embed.proj.weight"] = F.interpolate(
        raw_dino["patch_embed.proj.weight"].float(), size=(16, 16),
        mode="bicubic", align_corners=False)
    converted_dino["pos_embed"] = torch.cat((
        raw_dino["pos_embed"][:, :1],
        F.interpolate(raw_dino["pos_embed"][:, 1:].reshape(1, 37, 37, 1024)
                      .permute(0, 3, 1, 2), size=(32, 32), mode="bicubic",
                      align_corners=False).permute(0, 2, 3, 1).reshape(1, 1024, 1024)), dim=1)
    assert converted_dino["pos_embed"].shape == (1, 1025, 1024)
    del raw_dino
if RESUME_CHECKPOINT is None:
    dino_path = (Path(PRETRAINED_DINO_PATH) if PRETRAINED_DINO_PATH is not None
                 else Path(SHARED_WEIGHT_ROOT) / Path(DINO_URL).name)
    if not dino_path.is_file():
        raise FileNotFoundError(f"DINO checkpoint is missing: {dino_path}")
    digest = hashlib.sha256()
    with dino_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    DINO_CHECKPOINT_SHA256 = digest.hexdigest()
    print("DINO checkpoint", dino_path, "SHA256", DINO_CHECKPOINT_SHA256, flush=True)
else:
    DINO_CHECKPOINT_SHA256 = None
torch.cuda.empty_cache()
