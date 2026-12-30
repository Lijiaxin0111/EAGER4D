"""Run the original harness inside an existing container, preserving its task contract."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import sys
import tomllib

from eager4d.backbone.tool.common import ADAPTER, RECONSTRUCTION, ROOT, ProtocolError, sha, write_json


def codex_command(cli, model, effort, timeout, base_url=None, catalog=None,
                  task_path='/task/TASK.md', workspace_path='/workspace'):
    command = cli.command(task_path, workspace_path, model, effort, timeout)
    command[2] += ' --disable memories --disable external_agent_memory_import'
    if base_url:
        # The original Agent.command stays intact; only the provider route is
        # overridden, leaving the requested model and reconstruction task alone.
        command[2] += ' -c ' + shlex.quote('openai_base_url=' + json.dumps(base_url))
    if catalog:
        command[2] += ' -c ' + shlex.quote('model_catalog_json=' + json.dumps(str(catalog)))
    return command


def fresh_codex_home(source, destination):
    """Copy provider configuration, never sessions, memories or skills."""
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / 'config.toml', destination / 'config.toml')
    cfg = tomllib.loads((source / 'config.toml').read_text())
    catalog = cfg.get('model_catalog_json')
    if catalog:
        original = Path(catalog).expanduser()
        if not original.is_absolute():
            original = source / original
        catalog = destination / 'models.json'
        shutil.copy2(original, catalog)
        # A frozen run must not depend on its source profile remaining in place.
        config_path = destination / 'config.toml'
        head, separator, tail = config_path.read_text().partition('\n[')
        head, count = re.subn(r'(?m)^\s*model_catalog_json\s*=.*$',
                              lambda _: 'model_catalog_json = ' + json.dumps(str(catalog)), head)
        if count != 1:
            raise ProtocolError('Cannot relocate provider model_catalog_json safely')
        config_path.write_text(head + separator + tail)
    return catalog


class ContractPaths:
    """Provide the original /workspace, /task and /input paths for one run."""
    def __init__(self, root='/'):
        self.root = Path(root)
        self.links = []
        self.created_input = False

    def bind(self, workspace, context, video):
        pairs = [(self.root / 'workspace', workspace), (self.root / 'task', context),
                 (self.root / 'input/reference.mp4', video)]
        for path, target in pairs:
            if path.exists() or path.is_symlink():
                raise ProtocolError('Existing container contract path is in use: ' + str(path))
        if not (self.root / 'input').exists():
            (self.root / 'input').mkdir()
            self.created_input = True
        for path, target in pairs:
            path.symlink_to(target, target_is_directory=Path(target).is_dir())
            self.links.append((path, str(target)))

    def close(self):
        for path, target in reversed(self.links):
            if path.is_symlink() and os.readlink(path) == target:
                path.unlink()
        if self.created_input:
            try:
                (self.root / 'input').rmdir()
            except OSError:
                pass


def configure_contract_paths(native, public_checker, root):
    """Give a current-container run unique paths while preserving the task contract."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    workspace = root / 'workspace'
    task = root / 'task'
    video = root / 'input/reference.mp4'
    paths = {'WORKSPACE_DIR': workspace, 'WORLD_DIR': workspace / 'world',
             'SOLUTION_DIR': workspace / 'solution',
             'SOLUTION_ENTRYPOINT': workspace / 'solution/build.sh',
             'VIDEO_PATH': video, 'TASK_MOUNT': task}
    for name, value in paths.items():
        setattr(native, name, value)
    # Keep helper modules imported by the host process consistent with infer.py.
    if str(RECONSTRUCTION) not in sys.path:
        sys.path.insert(0, str(RECONSTRUCTION))
    import checker.paths as native_paths
    for name, value in paths.items():
        if hasattr(native_paths, name):
            setattr(native_paths, name, value)
    public_checker.mkdir(parents=True, exist_ok=True)
    (public_checker / 'paths.py').write_text(
        '"""Per-run paths for the unchanged 4DCodeBench checker."""\n'
        'from pathlib import Path\n'
        f'WORKSPACE_DIR = Path({str(workspace)!r})\n'
        'WORLD_DIR = WORKSPACE_DIR / "world"\n'
        'SOLUTION_DIR = WORKSPACE_DIR / "solution"\n'
        'SOLUTION_ENTRYPOINT = SOLUTION_DIR / "build.sh"\n'
        f'VIDEO_PATH = Path({str(video)!r})\n'
        'HOME_DIR = Path("/root")\n'
        '__all__ = ["HOME_DIR", "SOLUTION_DIR", "SOLUTION_ENTRYPOINT", '
        '"VIDEO_PATH", "WORKSPACE_DIR", "WORLD_DIR"]\n', encoding='utf-8')
    return root


def task_with_inputs(text, video, workspace, settings, gpu_description):
    """State this task's exact input and assigned compute before the native task."""
    return (f'Reference video for this task (read-only): `{video}`.\n'
            f'Working directory: `{workspace}`. Use this video directly; no input-video search is needed.\n'
            f'Python: `{settings["python"]}`. Blender: `{settings["blender"]}`.\n'
            f'Assigned GPU: {gpu_description}. CUDA_VISIBLE_DEVICES={settings.get("gpu", 2)}; '
            'CUDA-aware tools see the assigned GPU as device 0 (`cuda:0`).\n'
            'Use the assigned GPU for image analysis and rendering when supported. '
            'For Blender Cycles, enable a supported OPTIX/CUDA device and set '
            '`scene.cycles.device = "GPU"`; check that it is actually enabled. '
            'Other host GPUs may be running concurrent tasks.\n\n' + text)


def declare_build_budget(text, max_build_runs):
    """Match the source video adapter's TASK notice without patching native infer.py."""
    notice = (f'\n\nThe harness permits at most {max_build_runs} executions of `bash build.sh` '
              'for this video. Further build attempts will be refused.\n')
    return text if notice in text else text + notice


def infer(out, cfg):
    sys.path[:0] = [str(RECONSTRUCTION / 'harness/runtime'), str(RECONSTRUCTION)]
    import infer as native
    # Original host_path resolves relative paths against the upstream checkout.
    # Resolve deployment paths here without patching the original implementation.
    cfg = {**cfg, **{key: str((ROOT / cfg[key]).resolve()) for key in
                    ('cases_root', 'data_root', 'runs_root', 'auth_root') if key in cfg}}
    from agents import agent
    from jobs import load_jobs

    settings = cfg['current_container']
    per_run_paths = settings.get('contract_isolation') == 'per-run'
    base_url = settings['base_url']
    source_home = Path(settings['codex_home']).resolve()
    if not (source_home / 'config.toml').is_file():
        raise ProtocolError('Missing run-local provider configuration. Prepare the run first.')
    public = out / 'runtime/public_python'
    public.mkdir(parents=True)
    shutil.copytree(RECONSTRUCTION / 'checker', public / 'checker',
                    ignore=shutil.ignore_patterns('__pycache__'))
    (public / 'config').mkdir()
    for name in ('__init__.py', 'world.py'):
        shutil.copy2(RECONSTRUCTION / 'config' / name, public / 'config' / name)
    os.environ['PYTHONPATH'] = str(public)
    os.environ['PATH'] = str(Path(settings['python']).parent) + os.pathsep + os.environ.get('PATH', '')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings.get('gpu', 2))
    gpu_query = subprocess.run(['nvidia-smi', '--id', str(settings.get('gpu', 2)),
                                '--query-gpu=name,memory.total', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=10)
    if gpu_query.returncode:
        raise ProtocolError('Cannot verify the assigned GPU: ' + gpu_query.stderr.strip())
    gpu_description = gpu_query.stdout.strip()
    profile = tomllib.loads((source_home / 'config.toml').read_text())
    provider = profile.get('model_providers', {}).get(profile.get('model_provider'), {})
    authorized_key_env = provider.get('env_key')
    for name in ('OMNI4D_JUDGE_API_KEY', 'OPENAI_BASE_URL', 'CODEX_THREAD_ID', 'CODEX_PARENT_THREAD_ID', 'CODEX_API_KEY', 'OPENAI_API_KEY'):
        if name != authorized_key_env:
            os.environ.pop(name, None)

    original_command = native.agent_command
    original_release = native.ownership_release_command
    contract = ContractPaths()

    def command(runtime, run_dir, case_dir, workspace, context, name, model, effort):
        nonlocal contract
        if name != 'codex':
            raise ProtocolError('Current-container transport currently supports the requested Codex agent')
        if per_run_paths:
            contract_root = configure_contract_paths(
                native, public / 'checker', run_dir / 'runtime/contract')
            # A symlink to /tmp makes shells resolve cwd outside the run. Put
            # the real workspace here so ../task and ../input also work.
            owned = contract_root / 'working'
            shutil.move(str(workspace), str(owned))
            workspace.symlink_to(owned, target_is_directory=True)
            # TASK.md contains two literal workspace references in addition to
            # the parameterized output paths; point those at this isolated run.
            task_entry = context / 'TASK.md'
            replacements = {'/workspace': str(contract_root / 'workspace'),
                            '/input/reference.mp4': str(contract_root / 'input/reference.mp4'),
                            '/task': str(contract_root / 'task')}
            task_entry.write_text(re.sub(r'/workspace\b|/input/reference\.mp4\b|/task\b',
                                         lambda match: replacements[match.group()],
                                         task_entry.read_text()))
            contract = ContractPaths(contract_root)
        contract.bind(workspace, context, case_dir / 'reference.mp4')
        task_entry = context / 'TASK.md'
        task_text = declare_build_budget(task_entry.read_text(), int(runtime['agent'].get('max_build_runs', 3)))
        task_entry.write_text(task_with_inputs(task_text,
                              contract.root / 'input/reference.mp4',
                              contract.root / 'workspace', settings, gpu_description))
        shutil.copytree(context, run_dir / 'task')
        home = run_dir / 'session/.codex'
        catalog = fresh_codex_home(source_home, home)
        os.environ['CODEX_HOME'] = str(home)
        write_json(run_dir / 'transport.json', {
            'backend': 'current-container', 'harness': 'original infer.one_infer + Agent.command',
            'task_sha256': {p.name: sha(p) for p in context.glob('*.md')},
            'codex_home': str(home), 'requested_model': model, 'actual_model': None,
            'provider_source_home': str(source_home), 'provider_config_sha256': sha(home / 'config.toml'),
            'model_catalog_sha256': sha(catalog) if catalog else None,
            'base_url': base_url,
            'workspace': str(workspace), 'gpu': settings.get('gpu', 2),
            'input_video': str(contract.root / 'input/reference.mp4'),
            'gpu_description': gpu_description, 'explicit_task_inputs': True,
            'fresh_session': True, 'cross_video_memory': False, 'os_isolation_verified': False,
            'contract_transport': ('run-local temporary paths' if per_run_paths else
                                   'temporary symlinks inside the existing container')})
        command = codex_command(agent(name), model, effort,
                                int(runtime['agent']['timeout_sec']), base_url, catalog,
                                task_path=str(contract.root / 'task/TASK.md'),
                                workspace_path=str(contract.root / 'workspace'))
        report = run_dir / 'session/.codex/sessions/omnirsi_build_guard.jsonl'
        return [sys.executable, str(ADAPTER / 'build_guard.py'),
                '--max-build-runs', str(runtime['agent'].get('max_build_runs', 3)),
                '--report', str(report), '--', *command]

    native.agent_command = command
    native.ownership_release_command = lambda *arguments: None
    lock_path = (out / 'runtime/contract.lock' if per_run_paths else
                 Path('/tmp/omnirsi-container-contract.lock'))
    results = []
    original_paths = {name: getattr(native, name) for name in (
        'WORKSPACE_DIR', 'WORLD_DIR', 'SOLUTION_DIR', 'SOLUTION_ENTRYPOINT', 'VIDEO_PATH', 'TASK_MOUNT')}
    try:
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for job in load_jobs(out / 'jobs.toml'):
                try:
                    case = job['case']
                    destination = Path(cfg['runs_root']) / case / f"{job['agent']}-{job['model']}-{job['effort']}" / str(job['trial'])
                    if destination.exists():
                        raise ProtocolError('Refuse overwriting an existing native attempt')
                    write_json(out / 'progress.json', {'status': 'RECONSTRUCTING', 'active': case,
                                                       'completed': len(results), 'model': job['model']})
                    # Context rendering precedes agent_command. Start each job
                    # from the native paths, then rewrite its context once.
                    for name, path in original_paths.items():
                        setattr(native, name, path)
                    record = native.one_infer(job, cfg, False)
                    results.append(record)
                finally:
                    contract.close()
                    # Keep generated code's absolute paths usable after the
                    # temporary workspace has been collected into this run.
                    if per_run_paths and (destination / 'workspace').is_dir() and (destination / 'task').is_dir():
                        ContractPaths(contract.root).bind(destination / 'workspace',
                                                          destination / 'task',
                                                          Path(cfg['cases_root']) / case / 'reference.mp4')
                        for name in ('world', 'solution'):
                            scratch = contract.root / 'working' / name
                            delivered = destination / 'workspace' / name
                            if scratch.is_dir() and not scratch.is_symlink() and delivered.is_dir():
                                shutil.rmtree(scratch)
                                scratch.symlink_to(delivered, target_is_directory=True)
                    contract = ContractPaths()
    finally:
        native.agent_command = original_command
        native.ownership_release_command = original_release
        for name, path in original_paths.items():
            setattr(native, name, path)
    return int(not all(native.succeeded(record) for record in results))


def score(out, cfg):
    from eager4d.backbone.reconstruction.native import native_environment
    settings = cfg['current_container']
    python = settings['scorer_python']
    plan = json.loads((out / 'plan.json').read_text())
    directory = out / 'evaluation'
    directory.mkdir(exist_ok=True)
    prepare = directory / 'prepare_manifest.json'
    write_json(prepare, [{'case': case} for case in plan['cases']])
    entries = []
    for case in plan['cases']:
        for trial in range(1, plan['trials'] + 1):
            relative = f"{case}/{plan['agent']}-{plan['model']}-{plan['effort']}/{trial}"
            entries.append({'case': case, 'world': f'runs/{relative}/workspace/world',
                            'out': f'runs/{relative}'})
    manifest = directory / 'manifest.json'
    write_json(manifest, entries)
    env = native_environment()
    cache = out / 'runtime/scorer_cache'
    env.update(CUDA_VISIBLE_DEVICES=str(settings.get('evaluation_gpu', settings.get('gpu', 2))),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HOME=str(cache / 'hf'),
               TORCH_HOME=str(cache / 'torch'), TORCH_EXTENSIONS_DIR=str(cache / 'extensions'),
               OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    tool_root = Path(settings['python']).parent.parent
    env['PATH'] = str(tool_root / 'bin') + os.pathsep + env.get('PATH', '')
    env['LD_LIBRARY_PATH'] = (str(tool_root / 'lib/python3.12/site-packages/nvidia/cudnn/lib') + os.pathsep
                              + str(tool_root / 'lib') + os.pathsep + env.get('LD_LIBRARY_PATH', ''))
    roots = ['--cases', str((ROOT / cfg['cases_root']).resolve()), '--data', cfg['data_root'],
             '--checkpoints', str((ROOT / cfg['scorer']['checkpoints']).resolve())]
    # The native prepare stage and scorer remain the original CLI implementations.
    first = subprocess.run([python, '-m', 'scorer.prepare', '--manifest', str(prepare), *roots],
                           cwd=ROOT, env=env)
    if first.returncode:
        return first.returncode
    return subprocess.run([python, '-m', 'scorer', '--manifest', str(manifest), *roots,
                           '--runs', cfg['runs_root']], cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'score'))
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    out = args.run.resolve()
    cfg = tomllib.loads((out / 'runtime.toml').read_text())
    return infer(out, cfg) if args.action == 'run' else score(out, cfg)


if __name__ == '__main__':
    raise SystemExit(main())
