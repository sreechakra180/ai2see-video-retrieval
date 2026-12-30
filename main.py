"""CLI: python main.py index|search (see README.md)."""
import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="index every video once")
    i.add_argument("--videos", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--fps", type=float, default=2.0)
    i.add_argument("--grid", default="2x3", help="tiles as ROWSxCOLS; 1x1 = full frame only")
    i.add_argument("--model", default=None, help="Hugging Face id (default depends on device)")
    i.add_argument("--device", default="auto")
    s = sub.add_parser("search", help="answer queries from a saved index")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="auto")
    s.add_argument("--sheet", default=None, help="also write a contact sheet JPEG here")
    s.add_argument("--verify", choices=["auto", "on", "off"], default="auto",
                   help="second-pass check by a vision-language model (auto: only with a GPU)")
    s.add_argument("--candidates", type=int, default=12, help="frames checked per query")
    s.add_argument("--screen", type=int, default=0, metavar="K",
                   help="first look at one small image per candidate and fully check only the best K (0: check all)")
    s.add_argument("--screen-side", type=int, default=640, metavar="PIXELS", help="longest image side for --screen")
    s.add_argument("--scan-side", type=int, default=0, metavar="PIXELS",
                   help="longest image side in the second-pass scan (0: stored size, slower)")
    s.add_argument("--strict-below", default="0", metavar="LOGODDS|off",
                   help="NOT_FOUND when the strict check of the best three moments stays below this ('off' skips it)")
    a = ap.parse_args()

    if a.cmd == "index":
        from vidsearch.indexer import build
        meta = build(a.videos, a.out, a.fps, tuple(int(x) for x in a.grid.lower().split("x")), a.model, a.device)
        print(json.dumps({k: meta[k] for k in ("model", "revision", "device", "stats")}, indent=1))
        return

    from vidsearch.encoder import pick_device
    from vidsearch.searcher import Searcher
    queries = json.loads(Path(a.queries).read_text(encoding="utf-8"))
    t = time.perf_counter()
    verifier = None
    if a.verify == "on" or (a.verify == "auto" and pick_device(a.device).startswith("cuda")):
        from vidsearch.verifier import Verifier
        verifier = Verifier(device=pick_device(a.device))
    se = Searcher(a.index, a.device, verifier=verifier, candidates=a.candidates,
                  screen=a.screen, screen_side=a.screen_side, scan_side=a.scan_side,
                  strict_below=None if a.strict_below == "off" else float(a.strict_below))
    load_s = time.perf_counter() - t
    if queries:
        se.search(queries[:1])  # warm-up, so the timing below excludes lazy init
    t = time.perf_counter()
    answers = se.search(queries)
    warm_ms = (time.perf_counter() - t) * 1000 / max(len(queries), 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(answers, indent=1), encoding="utf-8")
    if a.sheet:
        from vidsearch.sheet import answers_sheet
        answers_sheet(a.index, se.meta, queries, answers, a.sheet)
    print(json.dumps({"queries": len(queries), "model_load_s": round(load_s, 2),
                      "warm_ms_per_query": round(warm_ms, 2)}))


if __name__ == "__main__":
    main()
