"""Assessment-only completion on immutable public videos, before external scoring."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import tomllib

from eager4d.backbone.tool.common import ProtocolError, read_json, sha, write_json
from .self_evaluation import collect, collect_native, specification, validate_confidence

MAX_ATTEMPTS=3
PROMPT='''You are completing the internal visual self-assessment of a finished reconstruction.
You receive ONLY contact sheets from the public reference and the exact final render,
the frozen rubric, and public class guidance. The first sheet is reference; the second
is render. Timestamp labels identify sampled frames. No official evaluation results,
ground truth, masks, hidden questions or answers are available or may be requested.
Return EXACTLY scores, confidence, evidence, limitations as JSON. limitations is a
nonempty string or a bounded list of nonempty strings. scores must contain
every configured dimension once, finite values in the zero-to-one interval. confidence
is either one finite number with the same bounds, or an object with exactly the
same dimension keys as scores and finite zero-to-one confidence values. evidence
is a nonempty list of {time_seconds, observation}; use
the displayed times and visible comparisons. State limited sampling and occlusion.
These are subjective predictions, not actual benchmark measurements. The host binds
the immutable video hash; do not invent or return a hash. Do not produce code, rebuild,
request more reconstruction budget, copy a prior assessment or fabricate observations.
'''


def validate_prediction(value, manifests):
    """Normalize bounded formatting only; never infer or change predicted scores."""
    if not isinstance(value,dict) or set(value)!={'scores','confidence','evidence','limitations'}:
        raise ProtocolError('Return only scores, confidence, evidence and limitations')
    value=dict(value)
    if not isinstance(value['scores'],dict) or not value['scores']:
        raise ProtocolError('Provide scores for the configured dimensions')
    validate_confidence(value['confidence'],value['scores'])
    limitations=value['limitations']
    if isinstance(limitations,list):
        if not 1<=len(limitations)<=16 or any(not isinstance(x,str) or not x.strip() for x in limitations):
            raise ProtocolError('Limitations must contain bounded nonempty text')
        limitations='\n'.join(limitations)
    if not isinstance(limitations,str) or not 1<=len(limitations)<=4000:
        raise ProtocolError('Describe the limitations as text or a bounded list of text')
    value['limitations']=limitations
    visible_times=[t for manifest in manifests for t in manifest['sample_times_seconds']]
    evidence=value['evidence']
    if not isinstance(evidence,list) or not 1<=len(evidence)<=64:
        raise ProtocolError('Provide bounded evidence from the displayed sampled frames')
    for item in evidence:
        if not isinstance(item,dict) or set(item)!={'time_seconds','observation'}:
            raise ProtocolError('Use exactly time_seconds and observation per evidence item')
        timestamp=item['time_seconds']
        if type(timestamp) not in (int,float) or not any(abs(timestamp-t)<=.015 for t in visible_times):
            raise ProtocolError('Evidence must cite a displayed sampled-frame timestamp')
        if not isinstance(item['observation'],str) or not 1<=len(item['observation'])<=4000:
            raise ProtocolError('Provide a bounded public visual observation')
    return value


def contact_sheet(video, target, label, *, deadline):
    """CPU-only sampling of an explicitly supplied public video, no dataset access."""
    from PIL import Image,ImageDraw
    ffprobe=shutil.which('ffprobe');ffmpeg=shutil.which('ffmpeg')
    if not ffprobe or not ffmpeg:raise ProtocolError('FFmpeg/ffprobe are required for assessment-only completion')
    def remaining():
        budget=deadline-time.time()
        if budget<=0:raise ProtocolError('Original candidate deadline exhausted before assessment')
        return min(30,budget)
    info=json.loads(subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0',
        '-show_frames','-show_entries','frame=best_effort_timestamp_time',
        '-of','json',str(video)],timeout=remaining(),text=True))
    frame_times=[float(frame['best_effort_timestamp_time']) for frame in info['frames']]
    if not frame_times or not all(math.isfinite(t) and t>=0 for t in frame_times):
        raise ProtocolError('Cannot sample a video without valid decoded frame timestamps')
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(960,600),'white');draw=ImageDraw.Draw(sheet)
    frame_indices=[round((len(frame_times)-1)*i/5) for i in range(6)]
    timestamps=[frame_times[index] for index in frame_indices]
    for index,(frame_index,timestamp) in enumerate(zip(frame_indices,timestamps)):
        frame=target.parent/(target.stem+f'_{index}.png')
        # Select a decoded frame, rather than seeking just before container
        # duration (which can be after the final actual frame and emit no file).
        subprocess.run([ffmpeg,'-v','error','-i',str(video),'-frames:v','1',
            '-vf',f'select=eq(n\\,{frame_index}),scale=320:270:force_original_aspect_ratio=decrease',
            '-fps_mode','vfr','-y',str(frame)],
            check=True,capture_output=True,timeout=remaining())
        with Image.open(frame) as source:
            sheet.paste(source.convert('RGB'),((index%3)*320,(index//3)*300+24))
        draw.text(((index%3)*320+3,(index//3)*300+3),f'{label}  {timestamp:.3f} s',fill='black')
    sheet.save(target,quality=88)
    return dict(video_sha256=sha(video),sheet_sha256=sha(target),sample_times_seconds=timestamps)


def ensure(out, rubric, provider_run, *, deadline, public_guidance='', assessment_workspace=None):
    """No new reconstruction. Old rejected reports remain archived, never relabelled."""
    from eager4d.api import request
    from eager4d.reconstruction.routing import decode
    out=Path(out);plan=read_json(out/'plan.json')
    trial=out/'reconstruction/runs'/plan['cases'][0]/f"{plan['agent']}-{plan['model']}-{plan['effort']}/1"
    working=Path(assessment_workspace) if assessment_workspace is not None else trial/'runtime/contract/working'
    workspace=trial/'workspace';reference=trial/'runtime/contract/input/reference.mp4';video=workspace/'world/render.mp4'
    original=collect(workspace,rubric,assessment_workspace=working)
    if original['status']=='valid':return original
    provider=tomllib.loads((Path(provider_run)/'runtime/provider/config.toml').read_text())
    if provider['model']!=plan['model'] or provider.get('model_reasoning_effort','high')!=plan['effort']:
        raise ProtocolError('Assessment-only repair must use the same configured reconstruction model and effort')
    stage=out.parent/'self_evaluation_delivery';receipt_path=stage/'receipt.json'
    bindings=dict(video_sha256=sha(video),reference_sha256=sha(reference),rubric_sha256=original['rubric_sha256'])
    if receipt_path.exists():
        old=read_json(receipt_path)
        if old['bindings']!=bindings:raise ProtocolError('Cannot reuse assessment after its public inputs changed')
        raise ProtocolError('Assessment delivery remains blocked; use an independent recovery')
    write_json(stage/'original_assessment.json',original)
    images=[stage/'public/reference.jpg',stage/'public/render.jpg']
    try:
        manifests=[contact_sheet(reference,images[0],'REFERENCE',deadline=deadline),
                   contact_sheet(video,images[1],'RENDER',deadline=deadline)]
    except (ValueError,KeyError,OSError,subprocess.SubprocessError) as error:
        write_json(receipt_path,dict(status='BLOCKED',bindings=bindings,attempts=[],
            reason=str(error)[:1000],new_reconstructions=0,deadline_epoch=deadline))
        raise ProtocolError('Cannot create public assessment inputs: '+str(error)) from error
    write_json(stage/'public_inputs.json',dict(reference=manifests[0],render=manifests[1]))
    config=specification(rubric)
    prompt=PROMPT+'\nRUBRIC:\n'+json.dumps(config,ensure_ascii=False)+'\nPUBLIC CLASS GUIDANCE:\n'+public_guidance[:12000]
    attempts=[];result=None;failure=None
    for index in range(MAX_ATTEMPTS):
        attempt=stage/'attempts'/f'attempt_{index:02d}';response=None
        try:
            remaining=deadline-time.time()
            if remaining<=0:raise ProtocolError('Original candidate deadline exhausted')
            response=request(provider_run,prompt,attempt,images=images,timeout_sec=min(600,remaining))
            value=decode(response);write_json(attempt/'proposal.json',value)
            value=validate_prediction(value,manifests)
            if sha(video)!=bindings['video_sha256'] or sha(reference)!=bindings['reference_sha256']:
                raise ProtocolError('Public video changed during assessment')
            if time.time()>deadline:raise ProtocolError('Assessment response exceeded original candidate deadline')
            record=dict(value,video_sha256=bindings['video_sha256'],
                producer='same_model_assessment_only_repair',observation_scope='sampled_public_reference_and_final_render')
            temporary=attempt/'validated_record'
            write_json(temporary/'self_evaluation/latest.json',record)
            candidate=collect(workspace,rubric,assessment_workspace=temporary)
            if candidate['status']!='valid':raise ProtocolError(candidate.get('reason','Invalid self-assessment'))
            # Preserve the actual prior file. No frozen A or source run is edited.
            prior=working/'self_evaluation/latest.json'
            if prior.exists():
                archived=stage/'rejected_original'/('latest_'+sha(prior)+'.json')
                archived.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(prior,archived)
            write_json(prior,record)
            result=collect(workspace,rubric,assessment_workspace=working)
            attempts.append(dict(attempt=index,status='VALIDATED'));write_json(attempt/'validation.json',attempts[-1]);break
        except (ValueError,TypeError,KeyError,OSError,subprocess.SubprocessError) as error:
            failure=str(error)[:1000];attempts.append(dict(attempt=index,status='REJECTED',reason=failure))
            write_json(attempt/'validation.json',attempts[-1])
            prompt=PROMPT+'\nRUBRIC:\n'+json.dumps(config,ensure_ascii=False)+'\nPUBLIC CLASS GUIDANCE:\n'+public_guidance[:12000]+\
                '\nREPAIR:\n'+json.dumps(dict(error=failure,previous_response=response),ensure_ascii=False)
    receipt=dict(protocol='final-render-assessment-delivery-v1',bindings=bindings,attempts=attempts,
        status='DELIVERED' if result and result['status']=='valid' else 'BLOCKED',
        original_status=original['status'],new_reconstructions=0,deadline_epoch=deadline,
        reads_official_scores=False,source='same_configured_model_new_assessment_request',
        is_original_reconstruction_session_report=False)
    if failure:receipt['last_validation_error']=failure
    write_json(receipt_path,receipt)
    if (Path(provider_run)/'protocol.json').exists():
        from eager4d.reporting import costs
        costs(provider_run)
    if receipt['status']!='DELIVERED':raise ProtocolError('Final-video self-assessment delivery blocked: '+str(failure))
    return result


def require_train_deliveries(workspace):
    """Never promote a partially delivered successful reconstruction as complete RSI."""
    for receipt in Path(workspace).glob('explore_*/attempt_*/native/logs/run/receipt.json'):
        if read_json(receipt).get('returncode')!=0:continue
        node=receipt.parents[3]
        assessment=node/'self_evaluation.json'
        if not assessment.exists() or read_json(assessment).get('status')!='valid':
            raise ProtocolError('Train self-assessment delivery incomplete; repair before RSI learning: '+str(node))
