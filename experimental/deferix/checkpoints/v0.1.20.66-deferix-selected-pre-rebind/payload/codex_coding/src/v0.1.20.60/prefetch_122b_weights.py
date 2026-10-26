"""Read NFS weights sequentially into the OS page cache without disk copies."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

MODEL=Path('/data-aisoft/zhujianian/Uneed/huggingface_download/Qwen3.5-122B-A10B')
OUT=Path(__file__).resolve().parents[3]/'drafts/0925/datas/toolbench_122b_tp8/weight_prefetch.json'


def read_one(path):
    begin=time.monotonic()
    total=0
    with path.open('rb',buffering=0) as stream:
        while block:=stream.read(8*1024*1024):
            total+=len(block)
    assert total==path.stat().st_size
    return dict(file=path.name,bytes=total,seconds=time.monotonic()-begin)


if __name__=='__main__':
    begin=time.monotonic()
    rows=[]
    paths=sorted(MODEL.glob('*.safetensors'))
    assert len(paths)==39, len(paths)
    with ThreadPoolExecutor(max_workers=8) as executor:
        tasks=[executor.submit(read_one,path) for path in paths]
        for task in as_completed(tasks):
            rows.append(task.result())
            report=dict(status='completed' if len(rows)==len(paths) else 'running',
                        files=len(paths),completed=len(rows),workers=8,
                        seconds=time.monotonic()-begin,rows=rows)
            OUT.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
