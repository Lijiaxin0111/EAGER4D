"""No paid calls: verify frozen inputs, selected tools and importable dependencies."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib

from .entry import verify
from eager4d.backbone.tool.common import ProtocolError, write_json


def check(out):
    out=Path(out)
    plan=verify(out)
    from .scorer_overlay import materialize
    scorer_view=materialize(out)
    cfg=tomllib.loads((out/'config.toml').read_text())
    tools=cfg['current_container']
    for key in ('python','scorer_python','blender'):
        if not os.access(tools[key],os.X_OK):raise ProtocolError('Missing executable: '+key)
    program=('import json,platform; import torch,numpy; '
        'print(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,numpy=numpy.__version__)))')
    versions=json.loads(subprocess.check_output([tools['python'],'-B','-c',program],text=True,timeout=120))
    scorer_program=('import json,platform; import torch,numpy,skimage,imageio; '
        'print(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,numpy=numpy.__version__,skimage=skimage.__version__,imageio=imageio.__version__)))')
    scorer_versions=json.loads(subprocess.check_output([tools['scorer_python'],'-B','-c',scorer_program],text=True,timeout=120))
    versions['blender']=subprocess.check_output([tools['blender'],'--version'],text=True,timeout=30).splitlines()[0]
    if not shutil.which('codex'):raise ProtocolError('Codex CLI missing')
    if not (shutil.which('bwrap') or Path('.local/runtime-tools/bwrap').is_file()):
        raise ProtocolError('CUDA-safe isolation requires bubblewrap')
    result=dict(status='CHECKED_NO_MODEL_CALLS',profile=plan['profile'],versions=versions,
        scorer_versions=scorer_versions,scorer_implementation_aligned=True,
        scorer_view=str(scorer_view),
        paid_model_calls=0,gpu_reconstructions_started=0,
        gpu_and_reconstruction_integration_verified=False)
    provider=tomllib.loads((out/'runtime/provider/config.toml').read_text())
    key=provider.get('model_providers',{}).get(provider.get('model_provider'),{}).get('env_key')
    result.update(model=cfg['baseline']['model'],effort=cfg['baseline']['effort'],
        credential_env=key,credential_environment_set=bool(key and os.environ.get(key)),
        model_api_connectivity_verified=False)
    judge=cfg.get('evaluation',{}).get('vqa',{})
    judge_key=judge.get('key_env')
    result.update(judge_model=judge.get('model'),judge_credential_env=judge_key,
        judge_credential_environment_set=bool(judge_key and os.environ.get(judge_key)),
        judge_api_connectivity_verified=False)
    write_json(out/'preflight.json',result)
    return result
