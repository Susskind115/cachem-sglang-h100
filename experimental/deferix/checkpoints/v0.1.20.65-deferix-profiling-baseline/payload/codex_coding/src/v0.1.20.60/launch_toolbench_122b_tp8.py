"""Run the four ToolBench baseline points on Qwen3.5-122B-A10B TP8."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
MODEL=Path('/data-aisoft/zhujianian/Uneed/huggingface_download/Qwen3.5-122B-A10B')
OLD_MODEL=Path('/home/wuhang/models/Qwen3.5-35B-A3B')
SOURCE=ROOT/'drafts/0925/datas/toolbench/toolbench_workload.json'
OUT=ROOT/'drafts/0925/datas/toolbench_122b_tp8'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    hashes={}
    for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja'):
        hashes[name]=digest(MODEL/name)
        assert hashes[name]==digest(OLD_MODEL/name), f'Tokenizer mismatch: {name}'
    workload=json.loads(SOURCE.read_text())
    workload['contract'].update(tokenizer=str(MODEL),serving_model=MODEL.name,
        serving_tp=8,shared_input_tokens_from=str(SOURCE),tokenizer_compatibility_hashes=hashes)
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'toolbench_workload.json'
    if target.exists():
        assert json.loads(target.read_text())==workload
    else:
        target.write_text(json.dumps(workload,indent=2)+'\n')
    argv=[sys.executable,str(Path(__file__).with_name('run_quality_comb_rates.py')),
          '--systems','sglang','state_only','--rates','8','64',
          '--workload',str(target),'--output',str(OUT),
          '--model-path',str(MODEL),'--tp-size','8','--gpus','0,1,2,3,4,5,6,7']
    with (OUT/'driver.log').open('x') as log:
        process=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=process.pid,argv=argv,tokenizer_compatibility_hashes=hashes)
    (OUT/'driver.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
