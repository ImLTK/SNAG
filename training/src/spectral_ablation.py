"""Input policy for the five-channel SNAG spectral encoder."""

FULL_SPECTRAL = "rgb_nir_ndvi"
RGB_SPECTRAL = "rgb_only"
NIR_NDVI_SPECTRAL = "nir_ndvi_only"
SPECTRAL_MODES = (FULL_SPECTRAL, RGB_SPECTRAL, NIR_NDVI_SPECTRAL)


def spectral_input(spec, mode):
    """Keep encoder shape/weights while masking unused spectral inputs.

    Channels are source-normalized R, G, B, NIR and raw NDVI. Zero is a
    fixed, input-independent value for hidden channels. Do not mutate the
    loader batch: the four-channel MIM target still uses its own inputs.
    """
    if mode not in SPECTRAL_MODES:
        raise ValueError(f"Unknown spectral mode: {mode!r}")
    if spec.ndim != 4 or spec.shape[1] != 5:
        raise ValueError("Spectral input must have shape [batch, 5, height, width]")
    if mode == FULL_SPECTRAL:
        return spec
    masked = spec.clone()
    if mode == RGB_SPECTRAL:
        masked[:, 3:] = 0
    else:
        masked[:, :3] = 0
    return masked

