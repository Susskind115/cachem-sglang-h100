"""Read the specified WebGPT conversation and local SPC PDF without submission."""

import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.60/spc_histogram_reading"
PDF = ROOT / "docx/papers/2605.05219v1-spc.pdf"
URL = "https://share.snakegpt.vip/c/6ab57fe8-1e44-83ea-8286-3a797e1a8544"


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.chmod(OUT, 0o700)
    with pymupdf.open(PDF) as document:
        (OUT / "paper.txt").write_text("\n".join(
            f"\n=== PDF PAGE {i + 1} ===\n{page.get_text()}"
            for i, page in enumerate(document)
        ))
        for index in (3, 5, 6, 7, 8, 9):
            document[index].get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3)).save(str(OUT / f"page-{index + 1}.png"))
        print(json.dumps({"pdf_pages": len(document), "pdf_sha256": hashlib.sha256(PDF.read_bytes()).hexdigest(), "text": str(OUT / "paper.txt")}), flush=True)
    spec = importlib.util.spec_from_file_location("readonly_webgpt", ROOT / "codex_coding/src/v0.1.20.11/read_webgpt_conversation.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    url, conversation_id = reader.parse_target(URL)
    payload = await reader.read_conversation(url, conversation_id)
    path = OUT / "conversation.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.chmod(path, 0o600)
    text_path = OUT / "conversation.txt"
    text_path.write_text(reader.render_markdown(conversation_id, payload["messages"]))
    os.chmod(text_path, 0o600)
    print(json.dumps({"messages": payload["message_count"], "expansion": payload["expansion_audit"], "submission_actions": payload["submission_actions"], "text": str(text_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
