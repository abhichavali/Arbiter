"""Contact sheet of labeled examples: last head-left frame + label text (q_hat per option, yes/no labels).

    python scripts/remote/contact_sheet.py --labels DATA/labels/v1/train.jsonl --out sheet.png [--n 24] [--disturbed]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disturbed", action="store_true", help="only states recorded right after a disturbance")
    ap.add_argument("--cols", type=int, default=4)
    a = ap.parse_args()
    lab = Path(a.labels)
    rows = [json.loads(l) for l in lab.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "#" not in r["state_id"]]
    root = lab.parent.parent.parent
    dist = {}
    for shard in (root / "states").glob("*/shard_*.jsonl"):
        for l in shard.read_text().splitlines():
            if l.strip():
                d = json.loads(l)
                dist[d["state_id"]] = (d.get("disturbance"), d.get("source"), d.get("current_skill"))
    if a.disturbed:
        rows = [r for r in rows if dist.get(r["state_id"], (None,))[0]]
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.n]
    W, H, TW = 256, 256, 330
    cols = a.cols
    nrow = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (W + TW), nrow * H), "white")
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        with np.load(lab.parent / r["frames_path"]) as z:
            im = z["head_left"][-1]
        im = Image.fromarray(im).resize((W, H))
        x, y = (i % cols) * (W + TW), (i // cols) * H
        sheet.paste(im, (x, y))
        d, src, cur = dist.get(r["state_id"], (None, None, None))
        opts = r["options"]
        q = r["q_hat"]
        order = np.argsort(q)[::-1]
        lines = [r["state_id"][-24:], f"dist={d} src={src}", f"sub: {r['subgoal'][:44]}",
                 f"cur={cur} ot={r['on_track'] if r['on_track'] is None else round(r['on_track'], 2)} "
                 f"gr={round(r['goal_reached'], 2)} no={round(r['no_option'], 2)}"]
        for k in order[:9]:
            o = opts[k]
            pv = ",".join(str(v) for v in o["params"].values())
            lines.append(f"{q[k]:.2f} {o['skill']}({pv})"[:52])
        dr.multiline_text((x + W + 4, y + 2), "\n".join(lines), fill="black", spacing=2)
    sheet.save(a.out)
    print(f"wrote {a.out} ({len(rows)} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
