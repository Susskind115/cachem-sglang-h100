"""Run the requested Qwen3.5-9B TP4 ToolBench baseline points."""

import hashlib
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
MODEL=Path('/home/wuhang/models/Qwen3.5-9B')
REFERENCE=Path('/home/wuhang/models/Qwen3.5-35B-A3B')
SOURCE=ROOT/'drafts/0925/datas/toolbench/toolbench_workload.json'
OUT=ROOT/'drafts/0925/datas/toolbench_9b_tp4'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rates',type=int,nargs='+',choices=(4,8,16,32,64),default=[4,32])
    args=parser.parse_args()
    hashes={}
    for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja'):
        hashes[name]=digest(MODEL/name)
        assert hashes[name]==digest(REFERENCE/name), name
    workload=json.loads(SOURCE.read_text())
    workload['contract'].update(tokenizer=str(MODEL),serving_model=MODEL.name,
        serving_tp=4,shared_input_tokens_from=str(SOURCE),tokenizer_compatibility_hashes=hashes)
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'toolbench_workload.json'
    if target.exists():
        assert json.loads(target.read_text())==workload
    else:
        target.write_text(json.dumps(workload,indent=2)+'\n')
    argv=[sys.executable,str(Path(__file__).with_name('run_quality_comb_rates.py')),
        '--systems','sglang','state_only','--rates',*map(str,args.rates),
        '--workload',str(target),'--output',str(OUT),
        '--model-path',str(MODEL),'--tp-size','4','--gpus','4,5,6,7']
    name='driver_rates_'+'_'.join(map(str,args.rates))
    with (OUT/f'{name}.log').open('x') as log:
        process=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=process.pid,argv=argv,tokenizer_compatibility_hashes=hashes)
    (OUT/f'{name}.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
