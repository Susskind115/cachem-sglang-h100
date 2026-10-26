"""Extract the local SuffixReplay PDF by physical page; optionally render pages."""

import argparse
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "docx/papers/2609.33477v1-suffixreplay.pdf"
OUTPUT = ROOT / "codex_coding/results/v0.1.20.62/branch_workload_audit/paper"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", nargs="*", type=int, default=[],
                        metavar="PAGE", help="1-based physical pages to render")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with fitz.open(SOURCE) as document:
        print(f"Source: {SOURCE} | Physical pages: {len(document)}")
        for number, page in enumerate(document, 1):
            text = page.get_text("text", sort=False)
            target = OUTPUT / f"page_{number:03}.txt"
            target.write_text(text, encoding="utf-8")
            print(f"Page {number:02}: {len(text)} chars -> {target.name}")
        for number in args.render:
            if not 1 <= number <= len(document):
                parser.error(f"invalid physical page: {number}")
            target = OUTPUT / f"page_{number:03}.png"
            document[number - 1].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(target)
            print(f"Rendered: {target}")


if __name__ == "__main__":
    main()
