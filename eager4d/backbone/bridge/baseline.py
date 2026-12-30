from pathlib import Path
from eager4d.backbone.tool.common import digest, read_json, sha



def scoring_input_hash(annotation):
    annotation = Path(annotation)
    doc = read_json(annotation / 'annotation.json')
    doc.pop('video', None)  # deployment path changes do not change task content
    files = {str(p.relative_to(annotation)): sha(p) for p in sorted((annotation / 'export').rglob('*'))
             if p.is_file() and p.name != 'provenance.json'}
    return digest({'annotation': doc, 'export_files': files})
