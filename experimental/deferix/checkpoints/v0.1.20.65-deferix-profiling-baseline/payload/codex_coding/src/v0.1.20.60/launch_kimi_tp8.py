"""Start the readonly SGLang Kimi Linear server on the authorized eight GPUs."""

import json
import os
from pathlib import Path
import socket
import subprocess

ROOT=Path(__file__).resolve().parents[3]
MODEL=Path('/data-aisoft/zhujianian/Uneed/huggingface_download/Kimi-Linear-48B-A3B-Instruct')
OUT=ROOT/'drafts/0925/datas/kimi_linear_tp8'


if __name__=='__main__':
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        probe.bind(('127.0.0.1',30060))
    template=json.loads((ROOT/'drafts/0925/datas/toolbench/runs/rate8/sglang/server/launch.json').read_text())
    argv=list(template['argv'])
    argv[argv.index('--model-path')+1]=str(MODEL)
    argv[argv.index('--tp-size')+1]='8'
    argv.append('--trust-remote-code')
    env={k:v for k,v in os.environ.items() if not k.startswith(('SGLANG_','CONVREPLAY_','DEFERIX_'))}
    env.update(template['environment'])
    env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',PYTHONDONTWRITEBYTECODE='1')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'server.log').open('x') as log:
        process=subprocess.Popen(argv,cwd=template['repository'],env=env,
                                 stdin=subprocess.DEVNULL,stdout=log,
                                 stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(argv=argv,pid=process.pid,model=str(MODEL),tp=8,gpus=list(range(8)),
                 repository=template['repository'],head=template['head'],
                 environment={k:env[k] for k in template['environment']},
                 url='http://127.0.0.1:30060',scope='Readonly SGLang launch and generation smoke, not planner benchmark')
    (OUT/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
    old=ROOT/'drafts/0925/datas/toolbench_122b_tp8/status.json'
    state=json.loads(old.read_text())
    state.update(status='stopped_by_user_model_switch',replacement=MODEL.name,
                 reason='User requested Kimi while 122B weights were loading; no formal measurements completed')
    old.write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(receipt))
