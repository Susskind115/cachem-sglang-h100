"""Detach the controlled Factor experiment from the conversational session."""

import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'codex_coding/results/v0.1.20.60/factor_effect_probe_batch'

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    argv=[sys.executable,str(Path(__file__).with_name('measure_factor_effect.py'))]
    with (OUT/'driver.log').open('x') as log:
        process=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,
                                 stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'driver.json').write_text(json.dumps(dict(pid=process.pid,argv=argv),indent=2)+'\n')
    print(process.pid)
