"""Launch the four requested ToolBench baseline points durably."""

import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'drafts/0925/datas/toolbench'

if __name__=='__main__':
    argv=[sys.executable,str(Path(__file__).with_name('run_quality_comb_rates.py')),
          '--systems','sglang','state_only','--rates','8','64',
          '--workload',str(OUT/'toolbench_workload.json'),'--output',str(OUT)]
    with (OUT/'driver.log').open('x') as log:
        process=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=process.pid,argv=argv)
    (OUT/'driver.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
