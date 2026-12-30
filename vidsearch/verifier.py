"""Second pass: a small vision-language model answers yes/no per candidate."""
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

VERIFIER = "Qwen/Qwen3-VL-2B-Instruct"

ONE = ('Does this image show the following: "{q}"? Check every detail: objects, colours, clothing, '
       "positions and actions. Answer only Yes or No.")
SEQ = ("These are {n} consecutive video frames, {gap:.1f} seconds apart, in time order. Does the middle frame show the "
       'following, or the moment it happens: "{q}"? Use the other frames only to judge motion. Check every detail: '
       "objects, colours, clothing, positions and actions. Answer only Yes or No.")

STRICT = ('Description: "{q}". Compare it with the image word by word. If the image shows a different colour, a different '
          "object, a different action or a different place than described, the description is wrong. "
          "Is the description completely correct? Answer only Yes or No.")
STRICT_SEQ = ("These are {n} consecutive video frames, {gap:.1f} seconds apart, in time order. " + STRICT.replace(
    "the image shows", "the frames show").replace("the image", "the frames"))


def load_clip(paths, max_side=None):
    """Middle frame at stored size (or shrunk to max_side), neighbours at half size: they only have to show motion."""
    images = []
    for p in paths:
        im = Image.open(p)
        if max_side:
            im.thumbnail((max_side, max_side))  # keeps the aspect ratio, never enlarges
        images.append(im.convert("RGB"))
    mid = len(images) // 2
    return [im if k == mid else im.resize((im.width // 2, im.height // 2)) for k, im in enumerate(images)]


class Verifier:
    def __init__(self, model_id=VERIFIER, device="cuda", max_pixels=1280 * 736, batch=4):
        self.model_id, self.device, self.batch, self.max_pixels = model_id, device, batch, max_pixels
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.proc.tokenizer.padding_side = "left"
        self.proc.image_processor.size = {"shortest_edge": 256 * 256, "longest_edge": max_pixels}
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
        tok = self.proc.tokenizer
        ids = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})  # noqa: E731
        self.yes, self.no = ids(["Yes", "yes", " Yes"]), ids(["No", "no", " No"])

    @torch.inference_mode()
    def score(self, text, clips, gap=0.5, strict=False, max_side=None):
        """clips: list of equally long image-path lists. Returns log-odds of Yes per clip. max_side shrinks the images."""
        one, seq = (STRICT, STRICT_SEQ) if strict else (ONE, SEQ)
        out = []
        # Cap images, not clips, per batch: 4 clips x 3 full frames ran out of memory on a 16 GB T4.
        cap = self.batch
        if max_side:  # same pixels per batch as `batch` full images; the processor enlarges anything below 256 x 256 pixels
            cap = self.batch * self.max_pixels // max(max_side, 256) ** 2
        step = max(1, cap // len(clips[0])) if clips else 1
        for i in range(0, len(clips), step):
            chunk = clips[i:i + step]
            prompts, images = [], []
            for paths in chunk:
                q = (one if len(paths) == 1 else seq).format(q=text, n=len(paths), gap=gap)
                msg = [{"role": "user", "content": [{"type": "image"}] * len(paths) + [{"type": "text", "text": q}]}]
                prompts.append(self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
                images.append(load_clip(paths, max_side))
            enc = self.proc(text=prompts, images=images, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1].float()
            out += (logits[:, self.yes].logsumexp(-1) - logits[:, self.no].logsumexp(-1)).tolist()
        return out
