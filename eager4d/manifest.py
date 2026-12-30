"""Release integrity and paper inputs."""
from eager4d.paper.inputs import SPLITS, validate_splits
from eager4d.evolution import scorer_overlay
from eager4d.evolution.contract import SOURCE
from eager4d.aee.layer import implementation_hashes
from eager4d.backbone.reconstruction.upstream import PINS, verify_upstreams
from eager4d.backbone.tool.common import ROOT, ProtocolError, read_json, sha, tree_hashes

CONFIG = ROOT / 'configs'


def method_hashes():
    provenance = read_json(CONFIG / 'provenance.json')
    return provenance['method_implementation_hashes'], provenance['release_method_hashes']


def verify():
    verify_upstreams(SOURCE)
    provenance = read_json(CONFIG / 'provenance.json')
    _, distributed = method_hashes()
    if implementation_hashes() != distributed:
        raise ProtocolError('Method files differ from the release manifest')
    if tree_hashes(SOURCE / 'dream_rsi') != read_json(CONFIG / 'paper.json')['engine_hashes']:
        raise ProtocolError('Unrecognized engine tree')
    for name, expected in provenance['release_hashes'].items():
        if sha(ROOT / name) != expected:
            raise ProtocolError('Changed release file: ' + name)
    scorer_overlay.rendered_files()
    validate_splits(read_json(SPLITS))
    return dict(status='VERIFIED', core_files=len(implementation_hashes()), upstream=PINS,
                train=22, test=40)
