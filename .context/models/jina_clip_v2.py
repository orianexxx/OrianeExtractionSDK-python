import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL_ID = "jinaai/jina-clip-v2"  # multilingual v2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROC = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
MODEL = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True).to(DEVICE).eval()


def encode_images_pil(pil_imgs, dim=512):
    pix = PROC(images=pil_imgs, return_tensors="pt").pixel_values.to(DEVICE)
    with torch.no_grad():
        feats = MODEL.get_image_features(pix)  # (B, 1024)
    feats = feats[:, :dim].to(dtype=torch.float32)
    return feats.cpu().numpy()


def encode_texts(texts, dim=512):
    tok = PROC(text=texts, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        feats = MODEL.get_text_features(**tok)  # (B, 1024)
    feats = feats[:, :dim].to(dtype=torch.float32)
    return feats.cpu().numpy()
