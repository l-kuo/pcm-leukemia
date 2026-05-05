import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from torchvision.models import resnet50, ResNet50_Weights


class DinobloomLeukemia(nn.Module):
    """DINOv2 backbone with DinoBloom pretrained weights + linear classifier."""

    _VARIANT_MAP = {
        "s": ("dinov2_vits14", 384),
        "b": ("dinov2_vitb14", 768),
        "l": ("dinov2_vitl14", 1024),
        "g": ("dinov2_vitg14", 1536),
    }

    def __init__(self, num_classes=8, variant="b", pretrained=True, device="cpu"):
        super().__init__()
        dinov2_variant, embed_dim = self._VARIANT_MAP[variant]

        self.feature_extractor = torch.hub.load("facebookresearch/dinov2", dinov2_variant)
        num_tokens = int(1 + (224 / 14) ** 2)
        self.feature_extractor.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))

        if pretrained:
            ckpt_path = hf_hub_download(
                repo_id="MarrLab/DinoBloom",
                filename=f"pytorch_model_{variant}.bin",
            )
            ckpt = torch.load(ckpt_path, map_location=device)
            self.feature_extractor.load_state_dict(ckpt, strict=True)

        self.feature_extractor.head = nn.Identity()
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        logits = self.fc(features)
        return features, logits


class ResNet50Leukemia(nn.Module):
    """ResNet50 with ImageNet weights + linear classifier."""

    def __init__(self, num_classes=8):
        super().__init__()
        self.feature_extractor = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.feature_extractor.fc = nn.Identity()
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        logits = self.fc(features)
        return features, logits


def build_model(cfg):
    """Instantiate and optionally load weights for the model specified in cfg."""
    name = cfg.model.name

    if name == "dinobloom":
        print(f"Loading DinoBloom-{cfg.model.variant.upper()} model...")
        model = DinobloomLeukemia(
            num_classes=cfg.model.num_classes,
            variant=cfg.model.variant,
            pretrained=cfg.model.pretrained,
            device=cfg.device,
        )
    elif name == "resnet50":
        print("Loading ResNet50 model...")
        model = ResNet50Leukemia(num_classes=cfg.model.num_classes)
    else:
        raise ValueError(f"Unknown model name: {name!r}. Choose 'dinobloom' or 'resnet50'.")

    if cfg.model.weights:
        print(f"Loading weights from {cfg.model.weights} ...")
        state = torch.load(cfg.model.weights, map_location=cfg.device)
        model.load_state_dict(state, strict=True)

    if cfg.model.freeze_backbone:
        print("Freezing backbone parameters...")
        for param in model.feature_extractor.parameters():
            param.requires_grad = False

    _print_param_table(model)
    return model


def _print_param_table(model):
    print(f"\n{'PARAMETER':<40} {'REQUIRES GRAD'}")
    print("-" * 55)
    for name, param in model.named_parameters():
        print(f"{name:<40} {param.requires_grad}")
    print()
