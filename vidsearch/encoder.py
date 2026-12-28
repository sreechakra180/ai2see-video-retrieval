"""Image/text dual encoder wrapper (SigLIP2, SigLIP or CLIP from Hugging Face)."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import try_to_load_from_cache
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

GPU_MODEL = "google/siglip2-so400m-patch14-384"
CPU_MODEL = "google/siglip2-base-patch16-256"


def pick_device(device="auto"):
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def default_model(device):
    return GPU_MODEL if device.startswith("cuda") else CPU_MODEL


def _pooled(out):
    """transformers v5 returns an output object where v4 returned a tensor."""
    return out if torch.is_tensor(out) else out.pooler_output


def _revision(model_id):
    """Commit hash of the cached weights, e.g. .../snapshots/<sha>/config.json."""
    path = try_to_load_from_cache(model_id, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


class Encoder:
    def __init__(self, model_id, device="auto"):
        self.device = pick_device(device)
        self.model_id = model_id
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
        self.revision = _revision(model_id)
        proc = AutoImageProcessor.from_pretrained(model_id)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        size = proc.size
        self.res = size.get("height") or size.get("shortest_edge")
        self.mean = torch.tensor(proc.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, device=self.device).view(1, 3, 1, 1)
        self.is_siglip = "siglip" in self.model.config.model_type

    @torch.inference_mode()
    def encode_frame_crops(self, frames_bgr, boxes, batch=64):
        """frames x boxes -> (n_frames, n_boxes, dim) float32, L2-normalised.

        Crops are resized on the device by squashing to a square, so nothing at
        the frame edges is lost (CLIP's default centre crop drops ~44% of 16:9).
        """
        crops = []
        for f in frames_bgr:
            x = torch.from_numpy(np.ascontiguousarray(f[:, :, ::-1])).to(self.device)
            x = x.permute(2, 0, 1).unsqueeze(0).float() / 255
            for x0, y0, x1, y1 in boxes:
                crops.append(F.interpolate(x[:, :, y0:y1, x0:x1], (self.res, self.res),
                                           mode="bilinear", antialias=True, align_corners=False))
        px = ((torch.cat(crops) - self.mean) / self.std).to(self.dtype)
        out = [F.normalize(_pooled(self.model.get_image_features(pixel_values=p)).float(), dim=-1)
               for p in px.split(batch)]
        return torch.cat(out).view(len(frames_bgr), len(boxes), -1).cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, texts):
        if self.is_siglip:  # SigLIP was trained on lower-cased text padded to 64
            enc = self.tok([t.lower() for t in texts], padding="max_length", max_length=64,
                           truncation=True, return_tensors="pt")
            enc = {"input_ids": enc["input_ids"]}
        else:
            enc = dict(self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt"))
        enc = {k: v.to(self.device) for k, v in enc.items()}
        z = _pooled(self.model.get_text_features(**enc))
        return F.normalize(z.float(), dim=-1).cpu().numpy()
