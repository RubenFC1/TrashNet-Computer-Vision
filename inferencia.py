"""Preprocesamiento de evaluación e inferencia CPU sin descargas."""
import json

from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from entrenar_analista2 import MODELS, ROOT, RUN_SCHEMA, build_model, digest, pretrained_weights, protocol_signature

LABELS = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_IDS = {name: idx for idx, name in enumerate(LABELS)}


def load_model(path, config, expected_name, signature, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("schema") != RUN_SCHEMA or expected_name not in MODELS
            or checkpoint.get("model_name") != expected_name or checkpoint.get("config") != config
            or config["dataset"]["class_to_id"] != CLASS_IDS or checkpoint.get("signature") != signature
            or checkpoint["metrics"].get("model") != expected_name
            or checkpoint["metrics"].get("split") != "val"):
        raise ValueError(f"Modelo o protocolo incompatible: {path}")
    model = build_model(expected_name, None, len(LABELS))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), pretrained_weights(config, expected_name).transforms(), checkpoint["metrics"]


def load_delivery(run, version):
    config_path = ROOT / {"V1": "config.json", "V2": "config_generalizacion_v2.json"}[version]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    name = selection["selected_model"]
    path = run / "models" / f"{name}.pt"
    if digest(path) != selection["models"][name]["checkpoint_sha256"]:
        raise ValueError("El peso local difiere del checkpoint importado.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, transform, _ = load_model(path, config, name, protocol_signature(ROOT, config_path))
    return name, model, transform


def open_image(upload):
    try:
        with Image.open(upload, formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError("Usa una imagen de hasta 20 megapíxeles.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("No se pudo leer la imagen. Usa un archivo JPG, JPEG o PNG válido.") from error


@torch.inference_mode()
def classify(image, model, transform):
    probabilities = model(transform(image).unsqueeze(0)).float().softmax(dim=1)[0]
    if probabilities.numel() != len(LABELS) or not torch.isfinite(probabilities).all():
        raise ValueError("La salida del modelo es inválida.")
    return dict(zip(LABELS, probabilities.tolist()))
