"""Detach startup verification so conversation interruptions do not stop it."""

import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'drafts/0925/datas/kimi_linear_tp8'

if __name__=='__main__':
    argv=[sys.executable,str(Path(__file__).with_name('verify_kimi_ready.py'))]
    with (OUT/'verification.log').open('x') as log:
        process=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'verification_driver.json').write_text(json.dumps(dict(pid=process.pid,argv=argv),indent=2)+'\n')
    print(process.pid)
