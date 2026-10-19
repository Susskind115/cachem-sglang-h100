"""One observational run to retain actual early planner inputs for CPU replay."""

import asyncio
import hashlib
import json
from pathlib import Path

import run_anchor_handoff as runner

ROOT = runner.ROOT
OUT = ROOT / "codex_coding/results/v0.1.20.62/early_anchor_valuation"


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    runner.BASE = OUT / "run"
    runner.LAUNCH = Path(__file__).with_name("launch_early_anchor_valuation.py")
    receipt = dict(scope="One unchanged quality-comb32rps full Factor run, capturing actual dispatched snapshots through observation320",
                   sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            (Path(__file__),runner.LAUNCH,Path(runner.__file__),
                             Path(__file__).with_name("launch_anchor_handoff.py"))},
                   limits="No scoring, prior, cadence, budget or lifecycle changes. Snapshot serialization may affect scheduling; not a performance claim.")
    path = OUT / "capture_receipt.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(receipt,indent=2)+"\n")
    asyncio.run(runner.main())
