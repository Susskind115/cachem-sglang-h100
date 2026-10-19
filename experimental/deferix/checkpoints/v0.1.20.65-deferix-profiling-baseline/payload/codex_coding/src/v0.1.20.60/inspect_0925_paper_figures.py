"""Extract the local draft and render evaluation pages for visual inspection."""

from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "drafts/0925/0925draft.pdf"
OUT = ROOT / "codex_coding/results/v0.1.20.60/paper_0925_inspection"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(SOURCE) as document:
        (OUT / "paper.txt").write_text(
            "\n".join(
                f"\nPDF PAGE {index + 1}\n{page.get_text(sort=True)}"
                for index, page in enumerate(document)
            )
        )
        for number in (4, 10, 11, 12):
            document[number - 1].get_pixmap(
                matrix=pymupdf.Matrix(1.5, 1.5)
            ).save(OUT / f"page-{number}.png")
        print(f"Read {len(document)} pages; inspection artifacts: {OUT}")


if __name__ == "__main__":
    main()
