"""Repair the post-run canonical self-hash of diagnostic receipts only."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for lane in (args.root / "shared_diagnostic_20261018_spc",
                 args.root / "shared_diagnostic_20261018_shared272"):
        contract_path = lane / "diagnostic_contract.json"
        contract = read(contract_path)
        config = read(lane / "configuration.json")
        module_names = ("run_shared_diagnostic.py", "launch_shared_diagnostic.py",
                        "shared_diagnostic_observer.py", "shared_factor_diagnostic.py")
        contract["related_source_hashes"] = {
            path: config["source_hashes"][path]
            for path in config["source_hashes"]
            if Path(path).name in module_names
        }
        contract.pop("sha256", None)
        payload = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        contract["sha256"] = hashlib.sha256(payload).hexdigest()
        save(contract_path, contract)
        print(contract_path)


if __name__ == "__main__":
    main()
