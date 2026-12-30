"""Tools-free JSON requests through the configured model provider."""
import json
import base64
import os
from pathlib import Path
import time
import tomllib
import urllib.error
import urllib.request

from eager4d.backbone.tool.common import ProtocolError, write_json


def request(out,prompt,stage,*,images=(),timeout_sec=600):
    provider_file=Path(out)/'runtime/provider/config.toml'
    cfg=tomllib.loads(provider_file.read_text())
    provider=cfg['model_providers'][cfg['model_provider']]
    key=os.environ.get(provider.get('env_key',''))
    if not key:raise ProtocolError('Missing agent credential environment variable')
    wire=provider.get('wire_api','responses')
    urls=[]
    image_hashes=[]
    from eager4d.backbone.tool.common import sha
    for path in images:
        path=Path(path)
        if path.suffix.lower() not in ('.jpg','.jpeg','.png') or path.stat().st_size>4_000_000:
            raise ProtocolError('Only bounded public contact-sheet images are accepted')
        mime='image/png' if path.suffix.lower()=='.png' else 'image/jpeg'
        urls.append('data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode())
        image_hashes.append(sha(path))
    if wire=='responses':
        endpoint='/responses'
        content=([dict(type='input_text',text=prompt)]+[dict(type='input_image',image_url=u,detail='auto') for u in urls]) if urls else prompt
        payload=dict(model=cfg['model'],input=[dict(role='user',content=content)],stream=True,
                     reasoning=dict(effort=cfg.get('model_reasoning_effort','high')))
    elif wire=='chat':
        endpoint='/chat/completions'
        content=([dict(type='text',text=prompt)]+[dict(type='image_url',image_url=dict(url=u)) for u in urls]) if urls else prompt
        payload=dict(model=cfg['model'],messages=[dict(role='user',content=content)],stream=False,
                     reasoning_effort=cfg.get('model_reasoning_effort','high'))
    else:raise ProtocolError('Unsupported agent API protocol')
    headers={'Content-Type':'application/json','Authorization':'Bearer '+key}
    stage=Path(stage);stage.mkdir(parents=True,exist_ok=True)
    (stage/'prompt.txt').write_text(prompt)
    record=dict(stream=payload['stream'],status='REQUEST_STARTED',wall_seconds=None,usage=None,usd_cost=None,gpu_seconds=None,
                public_image_hashes=image_hashes)
    write_json(stage/'api_receipt.json',record)
    started=time.monotonic()
    try:
        req=urllib.request.Request(provider['base_url'].rstrip('/')+endpoint,
            data=json.dumps(payload).encode(),headers=headers)
        with urllib.request.urlopen(req,timeout=min(600, max(0.1, timeout_sec))) as response:
            body=read_response(response,started,stage,timeout_sec)
        write_json(stage/'response.json',body)
        record.update(status='RESPONSE_RECEIVED',response_id=body.get('id'),usage=body.get('usage'))
        if wire=='responses':
            text=body.get('output_text') or ''.join(part.get('text','') for item in body.get('output',[])
                if item.get('type')=='message' for part in item.get('content',[]) if part.get('type')=='output_text')
        else:text=body['choices'][0]['message']['content']
        return text
    except Exception as error:
        record.update(status='REQUEST_FAILED',error_type=type(error).__name__)
        if isinstance(error,urllib.error.HTTPError):
            record['http_status']=error.code
        raise ProtocolError('Abstractor request failed; inspect its redacted API receipt') from None
    finally:
        record['wall_seconds']=time.monotonic()-started
        write_json(stage/'api_receipt.json',record)


def read_response(response, started, stage, timeout_sec=600):
    """Read native JSON or Responses SSE without a proxy's idle-JSON timeout."""
    deadline=started+min(600,max(0.1,timeout_sec))
    if 'text/event-stream' not in response.headers.get('Content-Type','').lower():
        chunks=[];size=0
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Absolute provider request deadline exceeded')
            try:response.fp.raw._sock.settimeout(remaining)
            except AttributeError:pass
            chunk=response.read1(65536)
            if not chunk:break
            chunks.append(chunk);size+=len(chunk)
            if size>64_000_000:raise ValueError('Provider response exceeds bounded JSON size')
        return json.loads(b''.join(chunks))
    size=0;data=[];completed=None
    with (stage/'stream.jsonl').open('w') as log:
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Absolute provider request deadline exceeded')
            try:response.fp.raw._sock.settimeout(remaining)
            except AttributeError:pass
            line=response.readline(8_000_001)
            size+=len(line)
            if size>64_000_000 or len(line)>8_000_000:raise ValueError('Oversized provider stream')
            if not line and not data:break
            line=line.decode('utf-8').rstrip('\r\n')
            if line.startswith('data:'):data.append(line[5:].lstrip())
            if not line and data:
                payload='\n'.join(data);data=[]
                if payload=='[DONE]':break
                item=json.loads(payload)
                log.write(json.dumps(item,ensure_ascii=False)+'\n');log.flush()
                kind=item.get('type')
                if kind in ('response.completed','response.incomplete'):
                    completed=item.get('response');break
                if kind in ('error','response.failed'):
                    raise ConnectionError('Provider response stream failed; retained event receipt')
        if completed is None:
            raise ConnectionError('Provider stream ended without a completed response')
    return completed
