"""Config'den model oluşturma ve kayıtlı modeli yükleme — her yerde aynı fonksiyon kullanılır."""
import torch

from src.resnet import ResNet18
from src.vit import ViT


def build_model(cfg):
    """cfg["model"]: "vit" | "resnet";  cfg["model_kwargs"]: modele özel ayarlar (patch_size, pos_emb, width...)"""
    kw = cfg.get("model_kwargs", {})
    if cfg["model"] == "vit":
        return ViT(**kw)
    if cfg["model"] == "resnet":
        return ResNet18(**kw)
    raise ValueError(f"bilinmeyen model: {cfg['model']}")


def load_trained(path, device="cuda"):
    """runs/<koşu>/final.pt -> (model, cfg). Model eval modunda döner."""
    ck = torch.load(path, map_location=device)
    model = build_model(ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["config"]
