import torch
from jina_clip import JinaCLIP

device = "cuda" if torch.cuda.is_available() else "cpu"
model = JinaCLIP(pretrained="jina-clip-vit-base-patch32", device=device)
