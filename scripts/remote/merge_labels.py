"""Merge LabeledExample JSONL files from several data roots into one file with ABSOLUTE frames paths
(train_lora / offline eval resolve relative paths against the JSONL's own directory).

    python scripts/remote/merge_labels.py --out merged/train.jsonl ROOT1/labels/v13/train.jsonl ROOT2/labels/v13/train.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w") as f:
        for fn in a.files:
            base = Path(fn).resolve().parent
            for line in Path(fn).read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                d["frames_path"] = str((base / d["frames_path"]).resolve())
                if d.get("start_frame"):  # LFM3 option record (scripts/lfm3_enrich_labels.py)
                    d["start_frame"]["path"] = str((base / d["start_frame"]["path"]).resolve())
                for rec in (d.get("lag_frames") or {}).values():
                    rec["path"] = str((base / rec["path"]).resolve())
                f.write(json.dumps(d) + "\n")
                n += 1
    print(f"wrote {out}: {n} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
