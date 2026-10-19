"""Complete the bounded pressure comparison in a serial interleaved order."""

from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ORDER = (("spc", 1), ("lazy", 2), ("eager", 2), ("spc", 2),
         ("eager", 3), ("lazy", 3), ("spc", 3))

if __name__ == "__main__":
    for arm, repeat in ORDER:
        tag = f"candidate32768_{arm}_plain_r{repeat}_20261014"
        if arm == "spc" and repeat == 1:
            tag += "_retry"
        status = HERE.parents[1] / "results/v0.1.20.62" / tag / "status.json"
        if status.exists() and json.loads(status.read_text())["status"] == "complete":
            print(f"KEEP completed {tag}", flush=True)
            continue
        print(f"BEGIN {tag}", flush=True)
        subprocess.run([sys.executable, "-B", str(HERE / "run_lazy_candidate_pressure.py"),
                        "--tag", tag, "--arm", arm], check=True)
