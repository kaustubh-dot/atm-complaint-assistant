"""Optional Clef-Flash typed-choice adapter using the pinned local model-card runtime."""
import importlib.util
import hashlib
import json
import sys
from pathlib import Path
from choice_classifier import CRITERIA, INSTRUCTIONS, validate_choice

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'Cloudflare/clef-flash'
REVISION = '22b75507981345858dd152fbd9a6f8c0c4068b0a'
MODEL_DIR = ROOT / 'models' / 'clef-flash'
MANIFEST = ROOT / 'evaluation' / 'clef-manifest.json'


def verify_cache(path, manifest_path=MANIFEST):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest['revision'] != REVISION or manifest['model'] != MODEL_ID:
        raise ValueError('Clef manifest does not match the pinned model')
    verified_source = None
    for name, expected in manifest['sha256'].items():
        if name == 'joint_schema_model.py':
            verified_source = (Path(path) / name).read_bytes()
            if hashlib.sha256(verified_source).hexdigest() != expected:
                raise ValueError(f'Clef file does not match the pinned release: {name}')
            continue
        digest = hashlib.sha256()
        with (Path(path) / name).open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Clef file does not match the pinned release: {name}')
    return verified_source


def load_model_module(module_path, source_bytes=None):
    spec = importlib.util.spec_from_file_location('clef_joint_schema_model', module_path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        source = source_bytes if source_bytes is not None else Path(module_path).read_bytes()
        exec(compile(source, str(module_path), 'exec'), module.__dict__)
    except Exception:
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous
        raise
    return module


class ClefClassifier:
    def __init__(self, model_dir=MODEL_DIR, runner=None):
        self.revision = REVISION
        if runner is not None:
            self.runner = runner
            return
        path = Path(model_dir)
        module_path = path / 'joint_schema_model.py'
        if not module_path.is_file() or not (path / 'joint_head.safetensors').is_file():
            raise FileNotFoundError(f'Clef-Flash model cache missing: {path}')
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Clef-Flash model-card runtime requires an available CUDA device')
        source = verify_cache(path)
        if source is None:
            raise ValueError('Clef manifest does not contain the model source')
        # The model card's local inference uses its pinned joint_schema_model.py.
        module = load_model_module(module_path, source)
        model, processor = module.load_release_model(str(path), device='cuda', local_files_only=True)
        def run(text):
            record = {'model': 'clef-flash', 'state': text, 'questions': {'issue': {
                'type': 'choice', 'instructions': INSTRUCTIONS, 'criteria': CRITERIA}}}
            return module.systemone(model, processor, record)
        self.runner = run

    def predict(self, text):
        response = self.runner(text)
        answer = response['answers']['issue']
        return validate_choice(answer.get('choice'), answer.get('probabilities'))
