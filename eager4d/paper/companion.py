"""Host adapter for the pinned Omni4D-Evolve benchmark. No model credentials."""
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

PINS = Path(__file__).with_name('metadata') / 'companion.json'


def resolve(root=None):
    location = root if root is not None else os.environ.get('OMNI4D_ROOT')
    if not location:
        raise ValueError('Set OMNI4D_ROOT to the trusted Omni4D-Evolve checkout. '
                         'See docs/EVALUATION.md. Personal videos and --table3 work without it.')
    return Path(location).expanduser().resolve()


def _file_hash(root, name):
    path = root / name
    if not path.is_file():
        raise ValueError(f'Incomplete Omni4D-Evolve checkout. Missing {name}')
    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify(root):
    """Bind each reviewed catalog to its matching statistics module before import."""
    pins = json.loads(PINS.read_text(encoding='utf-8'))
    catalog = _file_hash(root, 'manifests/catalog.json')
    revision = pins['catalogs'].get(catalog)
    if revision is None:
        raise ValueError('Unsupported Omni4D checkout, changed file manifests/catalog.json. '
                         'See docs/EVALUATION.md for the pinned revision.')
    module = revision['module']
    files = pins['files'] | pins['profiles'][revision['profile']]
    files[f'src/evaluation/{module}.py'] = files.pop('statistics_sha256')
    for name, expected in files.items():
        if _file_hash(root, name) != expected:
            raise ValueError(f'Unsupported Omni4D checkout, changed file {name}')
    return module


def paper_split(root, split):
    """Translate the benchmark split to the immutable paper IDs by mask identity."""
    from .protocol import CHECKPOINTS
    from .inputs import tasks

    root = resolve(root)
    verify(root)
    catalog = json.loads((root / 'manifests/catalog.json').read_bytes())
    cases = json.loads((root / 'manifests/split.json').read_bytes())['cases']
    ids = [r['video_id'] for r in cases if r['split'] == split]
    order = catalog['evolution_order' if split == 'train' else 'test_video_ids']
    if ids != order or tuple(catalog['evaluation_checkpoints']) != CHECKPOINTS:
        raise ValueError('Omni4D-Evolve order or checkpoints differ from the paper')
    records = {r['video_id']: r for r in catalog['videos']}
    frozen = tasks(split)
    by_mask = {t['assets']['export/dynamic_mask.npz']: t for t in frozen}
    ordered = [by_mask.get(records[i]['mask_sha256']) for i in ids]
    if len(by_mask) != len(frozen) or ordered != frozen:
        raise ValueError('Omni4D-Evolve split, order or mask identity differs from the paper')
    return ordered


def invoke(root, **request):
    # Keep the generic "src" package and benchmark dependencies out of the agent.
    env = {key: os.environ[key] for key in ('SYSTEMROOT', 'PATH', 'TEMP', 'TMP', 'TMPDIR',
                                            'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES',
                                            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', 'NVIDIA_TF32_OVERRIDE',
                                            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS') if key in os.environ}
    process = subprocess.run(
        [sys.executable, '-I', '-B', '-X', 'utf8', str(Path(__file__).resolve()), str(resolve(root))],
        input=json.dumps(request, allow_nan=False), capture_output=True, encoding='utf-8', env=env)
    if process.returncode:
        raise ValueError('Omni4D evaluation failed: ' + process.stderr.strip())
    return json.loads(process.stdout)


def _worker(root, request):
    module = verify(root)
    sys.path.insert(0, str(root))
    from src.io import read_json, write_json

    if 'data' in request:
        from src.evaluation.benchmark.dataset import load_tasks

        with TemporaryDirectory() as directory:
            manifest = Path(directory) / 'paper.json'
            write_json(manifest, request['paper_cases'])
            return load_tasks(dict(root=request['data'], manifest=manifest))
    if 'fvd' in request:
        from src.evaluation.fvd import worker

        with TemporaryDirectory() as directory:
            spec = Path(directory) / 'input.json'
            output = Path(directory) / 'output.json'
            write_json(spec, dict(request['fvd'], output=str(output)))
            worker(spec)
            return read_json(output)
    statistics = import_module(f'src.evaluation.{module}').statistics

    return {metric: statistics(rows) for metric, rows in request['matrices'].items()}


if __name__ == '__main__':
    result = _worker(Path(sys.argv[1]), json.load(sys.stdin))
    print(json.dumps(result, allow_nan=False))
