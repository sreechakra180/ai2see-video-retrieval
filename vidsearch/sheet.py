"""Contact sheet rendering."""
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def render(tiles, out, cols=3, w=560, h=315, bar=62):
    """tiles: list of (image_path_or_None, caption)."""
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + bar)), "white")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for i, (path, cap) in enumerate(tiles):
        x, y = (i % cols) * w, (i // cols) * (h + bar)
        if path:
            sheet.paste(Image.open(path).convert("RGB").resize((w - 4, h)), (x, y))
        d.text((x + 6, y + h + 3), "\n".join(textwrap.wrap(cap, 70)[:3]), fill="black", font=font)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)


def answers_sheet(index, meta, queries, answers, out):
    files = {(f["video_id"], f["time_s"]): f["file"] for f in meta["frames"]}
    tiles = []
    for q, a in zip(queries, answers):
        f = files.get((a.get("video_id"), a.get("time_s")))
        where = f"{a['video_id']} @ {a['time_s']:.2f}s" if f else a["status"]
        tiles.append((Path(index) / "frames" / f if f else None,
                      f"{q['id']}  {where}  score {a.get('score')}\n{q['text']}"))
    render(tiles, out)
