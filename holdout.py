"""Guard held-out runs until configurations and human draft review are frozen."""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

ROOT = Path(__file__).resolve().parent
FREEZE = ROOT / 'evaluation' / 'freeze.json'
CLASSIFICATION_FREEZE = ROOT / 'evaluation' / 'classification-freeze.json'
CLASSIFICATION_FILES = (
    'data/examples.json', 'data/splits.json', 'data/labels.json',
    'evaluation/v1-selection.json', 'evaluation/v3-selection.json',
    'evaluation/deberta-calibration.json', 'evaluation/minilm-calibration.json', 'evaluation/v3-supplemental-cases.json',
    'evaluation/clef-manifest.json', 'evaluate.py', 'starter.py', 'classifier.py',
    'v3_classifier.py', 'clef_classifier.py',
    'choice_classifier.py', 'zeroshot_classifier.py', 'holdout.py',
    'prepare_data.py', 'train.py', 'freeze_evaluation.py',
    'requirements-ml.txt', 'requirements-zeroshot.txt',
    'requirements-clef.txt', 'models/v1-unigram.joblib', 'models/v1-unigram-bigram.joblib',
)
FILES = (
    'data/examples.json', 'data/splits.json', 'data/guidance.json',
    'evaluation/drafting_cases.json', 'evaluation/v3-supplemental-cases.json',
    'evaluation/v1-selection.json', 'evaluation/v2-selection.json', 'evaluation/v3-selection.json',
    'evaluation/deberta-calibration.json', 'evaluation/minilm-calibration.json', 'evaluation/clef-manifest.json',
    'evaluation/drafting-validation/qwen35-2b.json', 'evaluation/drafting-validation/qwen25-1.5b.json',
    'evaluation/drafting-human-review.json',
    'local_generation.py', 'zeroshot_classifier.py', 'clef_classifier.py',
    'pipeline.py', 'retrieval.py', 'starter.py', 'classifier.py', 'v3_classifier.py',
    'choice_classifier.py', 'evaluate.py', 'evaluate_drafting.py', 'calibrate_deberta.py',
    'train.py', 'prepare_data.py', 'holdout.py', 'freeze_evaluation.py', 'draft_review.py',
    'requirements-ml.txt', 'requirements-zeroshot.txt', 'requirements-clef.txt',
    'data/portfolio_guidance.json', 'portfolio_eval.py',
    'evaluation/portfolio/development-cases.json', 'evaluation/portfolio/reserved-cases.json',
    'evaluation/portfolio/development-results.json', 'evaluation/portfolio/human-review.json', 'portfolio_review.py',
    'models/v1-unigram.joblib', 'models/v1-unigram-bigram.joblib',
)
REVIEW_FILE = 'evaluation/drafting-human-review.json'
WRITER_FILES = {'qwen35-2b': 'models/Qwen3.5-2B-Q4_K_M.gguf',
                'qwen25-1.5b': 'models/qwen2.5-1.5b-instruct-q4_k_m.gguf'}


@contextmanager
def mutation_lock(root):
    """Serialize review, freeze and reservation writes across local processes."""
    lock_path = Path(root) / 'evaluation' / '.review.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+b') as lock:
        if fcntl:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        else:
            lock.seek(0)
            if not lock.read(1):
                lock.write(b'0')
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if fcntl:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            else:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def atomic_create_json(path, value):
    """Publish a complete JSON file without overwriting an existing target."""
    tmp = None
    published = False
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix='.review-tmp-', delete=False) as output:
            tmp = Path(output.name)
            json.dump(value, output, indent=2)
            output.write('\n')
            output.flush()
            os.fsync(output.fileno())
        os.link(tmp, path)
        published = True
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                if not published:
                    raise


def required_files(review, base_files=None):
    """Only tested writers need local weights in a frozen comparison."""
    base = FILES if base_files is None else base_files
    if REVIEW_FILE not in base:  # permits isolated guard tests without a review fixture
        return tuple(base)
    summaries = review.get('summaries', {})
    if set(summaries) != set(WRITER_FILES):
        raise RuntimeError('Human review lacks the writer availability records')
    writers = [WRITER_FILES[candidate] for candidate in WRITER_FILES
               if summaries[candidate].get('status') != 'untested']
    return (*base, *writers)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require_frozen():
    try:
        state = json.loads(FREEZE.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise RuntimeError('Held-out evaluation is locked until human draft review and configuration freeze') from None
    if not state.get('reviewer') or not state.get('review_notes') or not state.get('human_review_completed'):
        raise RuntimeError('Freeze lacks the required human review record')
    review = json.loads((ROOT / REVIEW_FILE).read_text(encoding='utf-8')) if REVIEW_FILE in FILES else {}
    if set(state.get('files', {})) != set(required_files(review)):
        raise RuntimeError('Freeze file list is incomplete')
    for name, expected in state['files'].items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f'Frozen input changed: {name}')
    return state


def require_classification_frozen():
    """Verify the classifier-only freeze independently of writer adjudication."""
    if not CLASSIFICATION_FREEZE.exists():
        require_frozen()
        return FREEZE
    state = json.loads(CLASSIFICATION_FREEZE.read_text(encoding='utf-8'))
    if state.get('scope') != 'classification' or set(state.get('files', {})) != set(CLASSIFICATION_FILES):
        raise RuntimeError('The original classification split was frozen at an earlier revision. Use its saved results or prepare a fresh split.')
    for name, expected in state['files'].items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f'Frozen classification input changed: {name}')
    return CLASSIFICATION_FREEZE


def reserve(kind, candidates, *, manifest=None):
    """Reserve each candidate's one held-out attempt before evaluating cases."""
    directory = ROOT / 'runs' / 'holdout-reservations'
    directory.mkdir(parents=True, exist_ok=True)
    with mutation_lock(ROOT):
        freeze_hash = digest(manifest if manifest is not None else FREEZE)
        created = []
        try:
            for candidate in sorted(set(candidates)):
                key = hashlib.sha256(f'{kind}:{candidate}'.encode()).hexdigest()
                path = directory / f'{key}.json'
                atomic_create_json(path, {'freeze_sha256': freeze_hash, 'kind': kind,
                                          'candidate': candidate, 'status': 'reserved'})
                created.append(path)
        except Exception as exc:
            for path in created:
                path.unlink(missing_ok=True)
            if isinstance(exc, FileExistsError):
                raise RuntimeError(f'Held-out attempt already reserved for {candidate}') from None
            raise
