import yaml
import torch
from types import SimpleNamespace


_VARIANT_MAP = {
    "s": ("dinov2_vits14", 384),
    "b": ("dinov2_vitb14", 768),
    "l": ("dinov2_vitl14", 1024),
    "g": ("dinov2_vitg14", 1536),
}


def _to_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    return obj


def load_config(path="config.yaml"):
    with open(path) as f:
        raw = yaml.safe_load(f)

    cfg = _to_namespace(raw)
    cfg.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    variant = cfg.model.variant
    cfg.model.dinov2_variant, cfg.model.embed_dim = _VARIANT_MAP[variant]

    return cfg
