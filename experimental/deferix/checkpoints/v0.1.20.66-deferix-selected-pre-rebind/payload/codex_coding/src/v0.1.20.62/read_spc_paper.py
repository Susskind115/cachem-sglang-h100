"""Extract local SPC paper pages and render selected equations for inspection."""

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--render", nargs="*", type=int, default=[])
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    pdf = ROOT / "docx/papers/2605.05219v1-spc.pdf"
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=True)
    with pymupdf.open(pdf) as document:
        pages = []
        for number, page in enumerate(document, 1):
            text = page.get_text(sort=True)
            (output / f"page-{number:02}.txt").write_text(text)
            pages.append(f"\n===== PDF PAGE {number} =====\n{text}")
        (output / "paper.txt").write_text("\n".join(pages))
        for number in args.render:
            document[number - 1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(
                output / f"page-{number:02}.png")
        manifest = dict(pdf=str(pdf), sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                        pages=len(document), metadata=document.metadata, rendered=args.render)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
