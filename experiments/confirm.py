"""Can a second, stricter question on the best frame catch near-misses such as a swapped colour?

usage: python experiments/confirm.py INDEX OUT.json MODEL DUMP.json [DUMP.json ...]
Uses the best frame per query from dump_odds.py, and tries prompts x views on it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.query import parse  # noqa: E402
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import ONE, Verifier  # noqa: E402
from vidsearch.video import crop_boxes  # noqa: E402

PROMPTS = {
    "match": ONE,
    "strict": ('Description: "{q}". Compare it with the image word by word. If the image shows a different colour, a different '
               "object, a different action or a different place than described, the description is wrong. "
               "Is the description completely correct? Answer only Yes or No."),
    "mismatch": ('Description: "{q}". Does any detail of this description (object, colour, clothing, action, place) disagree with '
                 "the image or have no evidence in it? Answer only Yes or No."),
}
se, v = Searcher(sys.argv[1]), Verifier(sys.argv[3])
where = {(a, float(b)): i for i, (a, b) in enumerate(zip(se.vid, se.t))}


@torch.inference_mode()
def ask(image, text):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    enc = v.proc(text=[v.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)], images=[[image]],
                 return_tensors="pt").to("cuda")
    z = v.model(**enc, logits_to_keep=1).logits[0, -1].float()
    return float(z[v.yes].logsumexp(-1) - z[v.no].logsumexp(-1))


out = {}
for path in sys.argv[4:]:
    for qid, d in json.loads(Path(path).read_text()).items():
        cap = parse(d["text"]).caption
        i = where[d["frames"][0][0], d["frames"][0][1]]
        im = Image.open(se.dir / se.meta["frames"][i]["file"]).convert("RGB")
        sims = se.emb[i].astype(np.float32) @ se.enc.encode_text([cap])[0]
        x0, y0, x1, y1 = crop_boxes(im.width, im.height, *se.meta["grid"])[int(sims[1:].argmax()) + 1]
        views = {"full": im, "crop": im.crop((x0, y0, x1, y1))}
        out[qid] = {"text": d["text"], "scan": d["frames"][0][3],
                    **{f"{p}/{w}": round((-1 if p == "mismatch" else 1) * ask(view, t.format(q=cap)), 2)
                       for p, t in PROMPTS.items() for w, view in views.items()}}
        print(qid, out[qid], flush=True)
        Path(sys.argv[2]).write_text(json.dumps(out, indent=0))
