"""Launch the relocated native tools without changing their arguments or metrics."""
import os
import subprocess
import sys

from eager4d.backbone.tool.common import RECONSTRUCTION, ROOT, ProtocolError


MODULES = {'score': 'scorer', 'prepare': 'scorer.prepare', 'viz': 'visualizer',
           'check': 'checker', 'preview': 'checker.preview'}
SCRIPTS = {'infer': 'harness/runtime/infer.py', 'harness-score': 'harness/runtime/score.py',
           'viewer': 'viewer/server.py'}
ACTIONS = tuple((*SCRIPTS, *MODULES))


def native_environment(environment=None):
    """Keep native package names available to the CLI and its spawned workers."""
    env = dict(os.environ if environment is None else environment)
    previous = env.get('PYTHONPATH')
    env['PYTHONPATH'] = os.pathsep.join([str(RECONSTRUCTION), str(ROOT), *([previous] if previous else [])])
    return env


def native_command(action, arguments=(), *, python=sys.executable):
    if action in MODULES:
        entry = ['-m', MODULES[action]]
    elif action in SCRIPTS:
        entry = [str(RECONSTRUCTION / SCRIPTS[action])]
    else:
        raise ProtocolError('Unknown baseline action: ' + str(action))
    return [str(python), *entry, *map(str, arguments)]


def run(action, arguments=(), *, python=sys.executable):
    arguments = list(arguments)
    if arguments[:1] == ['--']:
        arguments = arguments[1:]
    # Relative user paths keep their original repository-root interpretation.
    return subprocess.run(native_command(action, arguments, python=python),
                          cwd=ROOT, env=native_environment()).returncode
