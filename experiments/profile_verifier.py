"""Where does the second pass spend its time? usage: profile_verifier.py INDEX [N_CLIPS]"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidsearch.searcher import Searcher  # noqa: E402
from vidsearch.verifier import SEQ, Verifier, load_clip  # noqa: E402

n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
v = Verifier()
se = Searcher(sys.argv[1], verifier=v)
T = defaultdict(float)


class timed:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        torch.cuda.synchronize()
        self.t = time.perf_counter()

    def __exit__(self, *_):
        torch.cuda.synchronize()
        T[self.name] += time.perf_counter() - self.t


visual = v.model.model.visual
inner = visual.forward


def visual_forward(*a, **k):
    with timed("vision tower"):
        return inner(*a, **k)


visual.forward = visual_forward
step = len(se.t) // (n + 1)
clips = [[se.dir / se.meta["frames"][j]["file"] for j in se.clip(i * step + 1)] for i in range(n + 1)]
with torch.inference_mode():
    for c, paths in enumerate(clips):
        if c == 1:
            T.clear()  # the first clip is warm-up
        with timed("decode + resize"):
            ims = load_clip(paths)
        msg = [{"role": "user", "content": [{"type": "image"}] * 3 + [{"type": "text", "text": SEQ.format(q="a dog", n=3, gap=.5)}]}]
        with timed("processor"):
            enc = v.proc(text=[v.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)],
                         images=[ims], return_tensors="pt").to("cuda")
        with timed("model total"):
            v.model(**enc, logits_to_keep=1)
print("tokens per clip", enc["input_ids"].shape[1], "patches", enc["pixel_values"].shape[0],
      "attention", v.model.config._attn_implementation, "threads", torch.get_num_threads())
for k, t in T.items():
    print(f"{k:16s} {1000 * t / n:7.0f} ms/clip")
