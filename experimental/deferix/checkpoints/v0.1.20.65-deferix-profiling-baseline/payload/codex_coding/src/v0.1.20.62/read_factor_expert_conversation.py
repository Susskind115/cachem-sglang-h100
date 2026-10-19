"""Read an existing expert discussion through the shared WebGPT limiter."""

import asyncio
import importlib.util
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
URL = "https://share.snakegpt.vip/c/6ad4b585-f340-83e9-958f-483445687acd"


async def main():
    source = ROOT / "codex_coding/src/v0.1.20.11/read_webgpt_conversation.py"
    spec = importlib.util.spec_from_file_location("readonly_webgpt", source)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    url, conversation = reader.parse_target(URL)
    output = ROOT / "codex_coding/results/v0.1.20.62/factor_expert_readonly_20261018"
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(output, 0o700)
    targets = [output / "conversation.json", output / "conversation.md"]
    if any(path.exists() for path in targets):
        raise RuntimeError("Existing export retained")
    payload = await reader.read_conversation(url, conversation)
    for path, content in zip(targets, (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        reader.render_markdown(conversation, payload["messages"]),
    )):
        with path.open("x", encoding="utf-8") as stream:
            os.chmod(path, 0o600)
            stream.write(content)
    print(json.dumps({key: payload[key] for key in (
        "message_count", "role_counts", "read_only", "submission_actions", "combined_text_sha256"
    )}, ensure_ascii=False))
    print(output)


if __name__ == "__main__":
    asyncio.run(main())
