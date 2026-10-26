"""Start selected baseline points independently of interactive tool sessions."""

import json
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'drafts/0925/datas'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rates', nargs='+', type=int, choices=(4, 8, 16, 32, 64), default=[4, 8, 16, 32])
    args = parser.parse_args()
    name = 'priority_driver' if args.rates == [4, 32] else 'priority_driver_rates_' + '_'.join(map(str, args.rates))
    argv = [sys.executable, str(Path(__file__).with_name('run_quality_comb_rates.py')),
            '--systems', 'sglang', 'state_only', '--rates', *map(str, args.rates)]
    with (OUT / f'{name}.log').open('x') as log:
        process = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    receipt = dict(pid=process.pid, argv=argv, log=str(OUT / f'{name}.log'))
    (OUT / f'{name}.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))
