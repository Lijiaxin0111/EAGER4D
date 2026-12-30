"""Independent vision QA on fixed reference evidence windows; answers never enter requests."""
import argparse
import base64
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

import cv2
import numpy as np

from eager4d.backbone.tool.common import sha, write_json

PROMPT = '''Judge the visible reconstruction, not the intended scene. The images are ordered
frames of ONE reconstructed video. Overview frames provide object context; answer the
question about the EVIDENCE WINDOW only. Do not infer a physical event merely because
it normally should happen. If a named object is absent throughout the provided views,
answer Missing. If objects are present but the described event does not occur, answer
No. If visibility or sampling cannot resolve the question, answer Unknown, not a guess.
Return JSON only: {"answer":"Yes|No|Missing|Unknown","reason":"brief visual evidence"}.
'''


def frame_indices(question, count, max_window=32):
    start, end = question['start'], question['end']
    if not 0 <= start <= end < count:
        raise ValueError('Invalid reference evidence frame interval')
    window = list(range(start, end + 1)) if end-start+1 <= max_window else sorted(set(
        np.linspace(start, end, max_window, dtype=int).tolist()))
    overview = sorted(set(np.linspace(0, count-1, min(8, count), dtype=int).tolist()))
    return overview, window


def normalized_question(text):
    # Mechanical wording correction only. Keep raw text beside the normalized question.
    malformed = re.fullmatch(r'(.+?)是否([^{}]+)}发生可见接触？', text)
    if malformed:
        return f'{malformed[1]}是否与{malformed[2]}发生可见接触？'
    if '{' in text or '}' in text:
        raise ValueError('Unresolved QA template placeholders')
    return text


def make_request(question, video, pts, frames_dir, model):
    overview, window = frame_indices(question, len(pts))
    text = normalized_question(question['text'])
    content = [{'type':'text','text': PROMPT + '\nQUESTION: '+text}]
    cap = cv2.VideoCapture(str(video))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(pts):
            raise ValueError('Candidate frame count differs from frozen reference; no time alignment is allowed')
        for group, indices in [('OVERVIEW', overview), ('EVIDENCE WINDOW', window)]:
            content.append({'type':'text','text':group})
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode candidate frame {i}')
                h,w=image.shape[:2]
                image=cv2.resize(image,(min(w,1280),round(h*min(w,1280)/w)),interpolation=cv2.INTER_AREA)
                path=frames_dir/f'{i:06d}.jpg'
                cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,92])
                content.append({'type':'text','text':f'frame={i}, reference time={pts[i]:.6f}s'})
                content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(path.read_bytes()).decode(),'detail':'original'}})
                if group=='EVIDENCE WINDOW' and question.get('roi'):
                    x0,y0,x1,y1=question['roi']
                    crop=image[max(0,int(y0*image.shape[0])):int(y1*image.shape[0]),max(0,int(x0*image.shape[1])):int(x1*image.shape[1])]
                    if not crop.size:
                        raise ValueError('Invalid fixed evidence region')
                    encoded=cv2.imencode('.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,94])[1].tobytes()
                    content.extend([{'type':'text','text':'Fixed reference ROI, same frame'},
                        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(encoded).decode(),'detail':'original'}}])
    finally:
        cap.release()
    return {'model':model,'messages':[{'role':'user','content':content}],
            'thinking':{'type':'disabled'},'temperature':0,'max_tokens':512,
            'response_format':{'type':'json_object'}}


def parse_answer(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Judge returned no visible answer; inspect saved response and token usage')
    text=re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    result=json.loads(text)
    if result.get('answer') not in ('Yes','No','Missing','Unknown'):
        raise ValueError('Judge returned an invalid answer')
    return result


def summarize(rows):
    known=[r for r in rows if r.get('prediction') not in (None,'Unknown')]
    correct=sum(r['prediction']==r['ground_truth'] for r in known)
    groups=defaultdict(list)
    for row in rows:
        groups[row['ground_truth']].append(row)
    per_class={key:sum(r.get('prediction')==r['ground_truth'] for r in values)/len(values)
               for key,values in groups.items()}
    unknown=len(rows)-len(known)
    return {'questions':len(rows),'resolved':len(known),'unknown':unknown,
            'accuracy_lower_bound':correct/len(rows) if rows else None,
            'accuracy_upper_bound':(correct+unknown)/len(rows) if rows else None,
            'balanced_accuracy_lower_bound':float(np.mean(list(per_class.values()))) if per_class else None,
            'per_class_accuracy_lower_bound':per_class,
            'status':'COMPLETE' if not unknown else 'NEEDS_REVIEW'}


def evaluate(run, video, *, api_base, model, template_disable_thinking=False,
             key_env='OMNI4D_JUDGE_API_KEY', prepare_only=False, output_root=None):
    run,video=Path(run),Path(video)
    qa_path=run/'dataset/annotation/export/qa.json'
    qa=json.loads(qa_path.read_text())
    out=Path(output_root) if output_root else run/'evaluation/interaction_vqa'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for q in qa['questions']:
        folder=out/q['id']
        folder.mkdir(exist_ok=True)
        frames=folder/'frames';frames.mkdir(exist_ok=True)
        try:
            payload=make_request(q,video,qa['pts'],frames,model)
            if template_disable_thinking:
                payload['chat_template_kwargs'] = {'enable_thinking': False}
        except Exception as exc:
            write_json(folder/'error.json',{'error_type':type(exc).__name__,'message':str(exc)})
            rows.append({'id':q['id'],'ground_truth':q['answer'],'prediction':None,'status':'PREPARATION_FAILED'})
            continue
        public={'id':q['id'],'text':normalized_question(q['text']),'raw_text':q['text'],
                'start':q['start'],'end':q['end'],'frame_indices':frame_indices(q,len(qa['pts'])),
                'roi':q.get('roi'),'prompt':PROMPT,'model':model,'temperature':0,
                'candidate_sha256':sha(video),'qa_source_sha256':sha(qa_path)}
        write_json(folder/'request_manifest.json',public)
        if prepare_only:
            continue
        response_path=folder/'response.json'
        # Never silently reuse an answer after changing the candidate or question protocol.
        request_hash=__import__('hashlib').sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        if response_path.exists():
            response=json.loads(response_path.read_text())
            if response['request_sha256']!=request_hash:
                raise ValueError('Stored judge response belongs to a different request')
        else:
            request=Request(api_base.rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),
                headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ[key_env]})
            last=None
            for attempt in range(3):
                try:
                    with urlopen(request,timeout=180) as result:
                        raw=json.load(result)
                    write_json(folder/f'attempt_{attempt + 1:02d}.json',
                               {'request_sha256':request_hash,'response':raw})
                    verdict=parse_answer(raw['choices'][0]['message']['content'])
                    response={'request_sha256':request_hash,'verdict':verdict,'response':raw}
                    write_json(response_path,response)
                    break
                except Exception as exc:
                    last=exc
                    if attempt<2:time.sleep(2)
            else:
                write_json(folder/'error.json',{'error_type':type(last).__name__})
                rows.append({'id':q['id'],'ground_truth':q['answer'],'prediction':None,'status':'API_FAILED'})
                continue
        rows.append({'id':q['id'],'category':q['category'],'ground_truth':q['answer'],
                     'prediction':response['verdict']['answer'],'reason':response['verdict'].get('reason')})
    result={'protocol':'interaction-window-vqa-v1','model':model,'api_base':api_base,
            'independent_session':True,'reference_answers_sent':False,
            'note':'Fixed overview plus dense reference windows; differs from native 16-frame VQA protocol',
            'summary':summarize(rows) if not prepare_only else {'status':'PREPARED'},'rows':rows}
    write_json(out/'result.json' if output_root else run/'scores/interaction_vqa.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--video',required=True,type=Path)
    p.add_argument('--api-base',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--key-env',default='OMNI4D_JUDGE_API_KEY')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();print(json.dumps(evaluate(a.run,a.video,api_base=a.api_base,model=a.model,
        key_env=a.key_env,prepare_only=a.prepare_only)['summary'],ensure_ascii=False))


if __name__=='__main__':
    main()
