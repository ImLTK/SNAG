"""Canonical run paths and disk identity, with no ML dependencies."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re

SCENARIOS = ("random", "e_to_w", "w_to_e", "colorado", "climate", "climate_hard",
             "forest", "forest_hard")
REPEATED = {"random", "e_to_w", "climate"}
PAPER_SEEDS = (42, 2025, 2026)
DEFAULT_SPECTRAL = "nir_ndvi_only"
MODE_TO_VARIANT = {DEFAULT_SPECTRAL: "nir_ndvi", "rgb_nir_ndvi": "5channels",
                   "rgb_only": "rgb_only"}
FIXED_LOSS = "proposal_fixed_v1"
DEFAULT_FLAGS = {key: True for key in ("use_spectral_branch", "use_c2_skip",
                "use_c1_refine", "use_mim", "use_proto")}
SAFE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Run:
    scenario: str
    seed: int
    spectral_mode: str
    variant: str
    model_flags: dict
    loss_strategy: str

    def folder(self, root):
        return (Path(root) / self.variant / self.spectral_mode / self.loss_strategy
                / self.scenario / f"seed_{self.seed}")

    def validate(self, payload, path):
        fields = {"scenario": self.scenario, "seed": self.seed,
                  "ablation_id": self.variant, "spectral_mode": self.spectral_mode,
                  "ablation_flags": self.model_flags, "loss_strategy": self.loss_strategy}
        for key, wanted in fields.items():
            actual = payload.get(key)
            if key == "loss_strategy" and actual is None:
                weights = payload.get("loss_weighting")
                actual = weights.get("strategy") if isinstance(weights, dict) else None
            if actual != wanted or type(actual) is not type(wanted):
                raise ValueError(f"Run identity mismatch for {key} in {path}")

    def completed(self, path):
        value = read_json(path)
        self.validate(value, path)
        if value.get("status") != "completed" or value.get("training_completed") is not True:
            raise ValueError(f"Result is not a completed run: {path}")
        for key in ("west_all_metrics", "test_all_metrics_fixed_0p5"):
            if not isinstance(value.get(key), dict) or not isinstance(value[key].get("dead_tree"), dict):
                raise ValueError(f"Completed result lacks {key}.dead_tree: {path}")
        return value


def resolve_run(scenario, seed, spectral_mode=None, ablation_config=None,
                loss_strategy=FIXED_LOSS):
    if scenario not in SCENARIOS or type(seed) is not int or seed < 0:
        raise ValueError("Unknown scenario or invalid seed")
    config = read_json(ablation_config) if ablation_config else {}
    mode = spectral_mode or config.get("spectral_mode", DEFAULT_SPECTRAL)
    if mode not in MODE_TO_VARIANT:
        raise ValueError(f"Unknown spectral mode: {mode!r}")
    variant = config.get("ablation_id", Path(ablation_config).stem if ablation_config
                         else MODE_TO_VARIANT[mode])
    for part in (variant, loss_strategy):
        if not isinstance(part, str) or not SAFE_COMPONENT.fullmatch(part):
            raise ValueError(f"Invalid run path component: {part!r}")
    if ablation_config and variant in MODE_TO_VARIANT.values():
        raise ValueError(f"Ablation ID {variant!r} is reserved for the full model")
    flags = config.get("model_flags", {})
    if (not isinstance(flags, dict) or set(flags) - DEFAULT_FLAGS.keys()
            or any(type(value) is not bool for value in flags.values())):
        raise ValueError("Ablation model_flags must contain recognized boolean flags")
    flags = DEFAULT_FLAGS | flags
    if not flags["use_spectral_branch"] and (flags["use_c2_skip"] or flags["use_c1_refine"]):
        raise ValueError("Spectral skip/refinement requires the spectral branch")
    return Run(scenario, seed, mode, variant, flags, loss_strategy)
