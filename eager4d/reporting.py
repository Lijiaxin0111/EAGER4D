"""Additional abstraction requests stay separate from baseline CLI and judge costs."""
from pathlib import Path
from eager4d.backbone.tool.common import read_json,write_json


def costs(out):
    out=Path(out)
    receipts=[]
    for stage in sorted((out/'abstraction').glob('A*')):
        attempts=sorted(stage.glob('attempts/attempt_*/api_receipt.json'))
        paths=attempts or ([stage/'api_receipt.json'] if (stage/'api_receipt.json').exists() else [])
        receipts.extend(dict(read_json(p),version=stage.name,phase='class_evolution',split='train',
            attempt=p.parent.name if attempts else None) for p in paths)
    receipts += [dict(read_json(p),version=p.relative_to(out/'routing').parts[1],
                      phase='public_class_routing',split=p.relative_to(out/'routing').parts[0])
                 for p in sorted((out/'routing').glob('**/api_receipt.json'))]
    for p in sorted((out/'learning').glob('A*/class_evaluator_delivery/attempts/*/api_receipt.json')):
        receipts.append(dict(read_json(p),version=p.relative_to(out/'learning').parts[0],
            phase='class_evaluator_delivery',split='train',attempt=p.parent.name))
    for p in sorted((out/'learning').glob('A*/baseline_evaluator_delivery/attempts/*/api_receipt.json')):
        receipts.append(dict(read_json(p),version=p.relative_to(out/'learning').parts[0],
            phase='baseline_evaluator_delivery',split='train',attempt=p.parent.name))
    for split in ('train','test'):
        for p in sorted((out/split).glob('A*/*/explore_*/attempt_*/self_evaluation_delivery/attempts/*/api_receipt.json')):
            receipts.append(dict(read_json(p),version=p.relative_to(out/split).parts[0],
                phase='final_render_assessment_repair',split=split,attempt=p.parent.name))
    rows=[]
    for receipt in receipts:
        usage=receipt.get('usage') or {}
        input_tokens=usage.get('input_tokens',usage.get('prompt_tokens'))
        output_tokens=usage.get('output_tokens',usage.get('completion_tokens'))
        details=usage.get('input_tokens_details',usage.get('prompt_tokens_details')) or {}
        rows.append(dict(version=receipt['version'],phase=receipt['phase'],split=receipt['split'],status=receipt['status'],attempt=receipt.get('attempt'),input_tokens=input_tokens,
            cached_input_tokens=details.get('cached_tokens'),output_tokens=output_tokens,
            total_tokens=input_tokens+output_tokens if type(input_tokens) is int and type(output_tokens) is int else None,
            wall_seconds=receipt.get('wall_seconds'),usd_cost=None,gpu_seconds=None))
    result=dict(role='class_evolution_and_public_routing',requests=rows,
        accounting_complete=bool(rows) and all(r['total_tokens'] is not None for r in rows),
        note='Additional to baseline CLI and Video QA accounting. Cached input is part of input. '
             'No baseline token-saving claim. Missing provider counters remain null.')
    write_json(out/'scores/abstraction_costs.json',result)
    return result
