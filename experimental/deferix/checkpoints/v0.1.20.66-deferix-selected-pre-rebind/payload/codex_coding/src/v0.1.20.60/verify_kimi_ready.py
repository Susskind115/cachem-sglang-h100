"""Wait for Kimi startup and verify an actual chat completion."""

import json
from pathlib import Path
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'drafts/0925/datas/kimi_linear_tp8'


def save(value):
    temporary=OUT/'status.json.tmp'
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(OUT/'status.json')


if __name__=='__main__':
    launch=json.loads((OUT/'launch.json').read_text())
    start=time.monotonic()
    try:
        while time.monotonic()-start<2400:
            log=(OUT/'server.log').read_text(errors='replace')
            if 'The server is fired up and ready to roll!' in log:
                break
            state_path=Path(f'/proc/{launch["pid"]}/stat')
            if not state_path.exists() or state_path.read_text().rsplit(')',1)[1].strip().startswith('Z'):
                raise RuntimeError('Server exited before readiness; inspect server.log')
            save(dict(status='loading',pid=launch['pid'],model=launch['model'],
                      tp=8,elapsed_s=time.monotonic()-start))
            time.sleep(5)
        else:
            raise TimeoutError('Kimi startup exceeded 2400 seconds')
        payload=dict(model='Kimi-Linear-48B-A3B-Instruct',
            messages=[dict(role='user',content='What is 2 + 2? Answer with only the number.')],
            temperature=0,max_tokens=32,stream=False)
        request=urllib.request.Request(launch['url']+'/v1/chat/completions',
            data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        begin=time.monotonic()
        with urllib.request.urlopen(request,timeout=180) as response:
            result=json.load(response)
        (OUT/'smoke.json').write_text(json.dumps(dict(request=payload,response=result,
            client_elapsed_s=time.monotonic()-begin),indent=2)+'\n')
        content=result['choices'][0]['message'].get('content')
        assert content and result['usage']['completion_tokens']>0, result
        save(dict(status='ready_and_generation_verified',url=launch['url'],pid=launch['pid'],
                  model=launch['model'],tp=8,gpus=list(range(8)),smoke_text=content,
                  state_only_compatibility='Not validated: current capture path is GDN-specific'))
        print(json.dumps(dict(status='ready',content=content)),flush=True)
    except BaseException as exc:
        save(dict(status='failed',error=repr(exc),pid=launch['pid']))
        raise
