"""Public-reference classification into frozen classes, cached once per task/version."""
import json
from pathlib import Path
import tomllib

from eager4d.backbone.tool.common import ProtocolError, digest, identifier, read_json, sha, write_json
from eager4d.heg.hierarchy import public_catalog, inherited_guidance
from eager4d.heg.schema import general_text, normalize_abstention
from eager4d.aee.prompts import ROUTE


def decode(text):
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    return json.loads(text)


def validate_response(response, document, recipe, members):
    """An explicit no-match is valid; a claimed match still needs public evidence."""
    if not isinstance(response,dict) or set(response)!={'selected_ids','visible_evidence','abstention_reason'}:
        raise ProtocolError('Unknown routing response fields')
    selected=response['selected_ids']
    if not isinstance(selected,list):
        raise ProtocolError('Selected class IDs must be a list')
    reason,normalizations=normalize_abstention(response['abstention_reason'],has_action=bool(selected))
    visible=response['visible_evidence']
    if not selected and visible=='':
        # Preserve the actual abstention instead of manufacturing a matching cue.
        general_text(reason)
    else:
        general_text(visible)
    text,paths=inherited_guidance(document,recipe,selected,members)
    return dict(response,abstention_reason=reason,response_normalizations=normalizations,
                paths=paths,guidance_sha256=digest(text),status='MATCHED' if paths else 'ABSTAINED'),text


def reference_sheet(out, task):
    """Read only the frozen public video, never its annotation, masks or QA."""
    video = Path(task['annotation']) / 'reference.mp4'
    if sha(video) != task['video_sha256']:
        raise ProtocolError('Public reference changed before mechanism classification')
    cfg = tomllib.loads((Path(out) / 'config.toml').read_text())
    from eager4d.backbone.bridge.knowledge import public_images
    sheet = public_images(Path(out), [dict(id=identifier(task['id']), video=str(video))], cfg['current_container'])[0][1]
    record = sheet.with_suffix('.public.json')
    wanted = dict(video_sha256=task['video_sha256'], sheet_sha256=sha(sheet))
    if record.exists() and read_json(record) != wanted:
        raise ProtocolError('Frozen public contact sheet changed')
    write_json(record, wanted)
    return sheet


def route(out, task, snapshot, document, recipe, members, *, prompt=ROUTE):
    out, snapshot = Path(out), Path(snapshot)
    if task.get('split') not in ('train', 'test'):
        raise ProtocolError('Unknown task split for public mechanism routing')
    stage = out / 'routing' / task['split'] / identifier(snapshot.name) / identifier(task['id'])
    # Snapshot names contain capital A; the common identifier validates these names.
    catalog = public_catalog(document, recipe, members)
    inputs = dict(video_sha256=task['video_sha256'], hierarchy_sha256=digest(document),
                  recipe_sha256=digest(recipe), catalog_sha256=digest(catalog), prompt_sha256=digest(prompt))
    result_file = stage / 'route.json'
    if result_file.exists():
        result = read_json(result_file)
        if result['inputs'] != inputs:
            raise ProtocolError('Cannot reuse a route after public input or frozen classes changed')
        if result['status'] == 'FAILED':
            raise ProtocolError('Previous class routing failed; no silent fallback')
        text, paths = inherited_guidance(document, recipe, result['selected_ids'], members)
        if paths != result['paths'] or digest(text) != result['guidance_sha256']:
            raise ProtocolError('Frozen routing output changed')
        return text, result
    stage.mkdir(parents=True, exist_ok=True)
    result = dict(inputs=inputs, selected_ids=[], paths=[], visible_evidence='',
                  abstention_reason='', status='EMPTY_HIERARCHY', guidance_sha256=digest(''))
    if catalog:
        from eager4d.api import request
        try:
            sheet = reference_sheet(out, task)
            context = dict(classes=catalog, max_route_leaves=recipe['max_route_leaves'])
            write_json(stage / 'public_input.json', dict(**context, **inputs, sheet_sha256=sha(sheet)))
            response = decode(request(out, prompt + '\nINPUT JSON:\n' + json.dumps(context), stage, images=[sheet]))
            validated,text=validate_response(response,document,recipe,members)
            result.update(validated)
        except (ProtocolError, ValueError, KeyError, TypeError, OSError) as error:
            result.update(status='FAILED', error_type=type(error).__name__)
            if isinstance(error, ProtocolError):
                result['error_reason'] = str(error)[:500]
            write_json(result_file, result)
            from eager4d.reporting import costs
            costs(out)
            raise ProtocolError('Public mechanism routing failed; inspect its receipt') from None
    write_json(result_file, result)
    from eager4d.reporting import costs
    costs(out)
    text, _ = inherited_guidance(document, recipe, result['selected_ids'], members)
    return text, result
