"""Expose only the declared, annotation-free feedback to Dream-RSI."""
import json
from pathlib import Path


def evaluate(program_path):
    # program.py is the entry of the archived solution bundle; it is not executed
    # again here. Native reconstruction and trusted scoring already ran once.
    node = Path(program_path).resolve().parent.parent
    receipt = json.loads((node / 'feedback.json').read_text())
    return {'combined_score': receipt['score'], 'feedback_metric': receipt['metric']}
