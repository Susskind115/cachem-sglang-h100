"""Sequential read-ahead for the Kimi NFS checkpoint; no model/disk mutations."""

import json
from pathlib import Path
import time

MODEL=Path('/data-aisoft/zhujianian/Uneed/huggingface_download/Kimi-Linear-48B-A3B-Instruct')
OUT=Path(__file__).resolve().parents[3]/'drafts/0925/datas/kimi_linear_tp8/weight_prefetch.json'

if __name__=='__main__':
    paths=sorted(MODEL.glob('*.safetensors'))
    assert len(paths)==20
    start=time.monotonic()
    rows=[]
    for path in paths:
        begin=time.monotonic()
        total=0
        with path.open('rb',buffering=0) as stream:
            while block:=stream.read(8*1024*1024):
                total+=len(block)
        assert total==path.stat().st_size
        rows.append(dict(file=path.name,bytes=total,seconds=time.monotonic()-begin))
        report=dict(status='completed' if len(rows)==20 else 'running',
                    completed=len(rows),files=20,workers=1,
                    seconds=time.monotonic()-start,rows=rows)
        OUT.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
