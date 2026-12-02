"""Capture development drafting outcomes for subsequent human claim review."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from local_generation import CANDIDATES, LocalGenerator, PROMPT
from pipeline import triage
from starter import read_records

ROOT = Path(__file__).resolve().parent
WEIGHTS = {'qwen25-1.5b': 'qwen2.5-1.5b-instruct-q4_k_m.gguf',
           'qwen35-2b': 'Qwen3.5-2B-Q4_K_M.gguf'}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preflight(candidate, generator):
    """Check reported model path, alias and runtime before a test attempt."""
    props = generator.properties()
    report = read_records(f'evaluation/drafting-validation/{candidate}.json')
    reported_path = Path(props.get('model_path', ''))
    if not reported_path.is_absolute():
        reported_path = ROOT / reported_path
    expected_path = ROOT / 'models' / WEIGHTS[candidate]
    if (props.get('model_alias') != candidate or reported_path.resolve() != expected_path.resolve()
            or props.get('build_info') != report['runtime_reported']['build_info']):
        raise RuntimeError('Local server alias, model path, or runtime differs from validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=CANDIDATES, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--server-pid', type=int, help='local llama-server PID for Linux peak RSS')
    args = parser.parse_args()
    generator = LocalGenerator(args.candidate, timeout=120)
    if args.split == 'test':
        from holdout import require_frozen, reserve
        try:
            require_frozen()
            selection = read_records('evaluation/v2-selection.json')
            if not selection.get('default'):
                if selection.get('tied_candidates'):
                    raise RuntimeError('Writer selection is tied; held-out drafting is withheld')
                raise RuntimeError('No writer passed human review; held-out drafting is withheld')
            review = read_records('evaluation/drafting-human-review.json')
            if review['summaries'][args.candidate]['status'] == 'untested':
                raise RuntimeError('This writer was unavailable during validation; revalidate it before a held-out attempt')
            preflight(args.candidate, generator)
            reserve('drafting', [args.candidate])
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    cases = [r for r in read_records('evaluation/drafting_cases.json') if r['split'] == args.split]
    guidance = {r['id']: r for r in read_records('data/guidance.json')}
    weights = ROOT / 'models' / WEIGHTS[args.candidate]
    revision = file_hash(weights) if weights.exists() else None
    try:
        props = generator.properties()
        runtime = {key: props.get(key) for key in ('model_alias', 'model_path', 'build_info', 'total_slots')}
    except Exception as exc:
        runtime = {'error': f'{type(exc).__name__}: {exc}'}
    try:
        warmup_start = time.perf_counter()
        generator.generate('The ATM kept my card; who handles my complaint?', 'other',
                           guidance['atm-other']['text'], 'card_retained')
        warmup = {'status': 'ok', 'elapsed_ms': (time.perf_counter() - warmup_start) * 1000}
    except Exception as exc:
        warmup = {'status': 'failure', 'error': f'{type(exc).__name__}: {exc}'}
    rows = []
    for case in cases:
        passage = guidance[case['gold_passage_id']]
        start = time.perf_counter()
        try:
            output = generator.generate(case['complaint'], case['issuer'], passage['text'], case['gold_issue'])
            status = 'needs_review' if 'NEEDS_REVIEW' in output.upper() else 'generated'
            error = None
        except Exception as exc:
            status, output, error = 'failure', None, f'{type(exc).__name__}: {exc}'
        elapsed = (time.perf_counter() - start) * 1000
        # Run the full classifier and routing separately; it is not the gold-passage writer comparison.
        full_start = time.perf_counter()
        full = triage(case['complaint'], case['issuer'], 'v2', args.candidate, generator=generator)
        full_elapsed = (time.perf_counter() - full_start) * 1000
        rows.append({'case_id': case['id'], 'split': case['split'], 'candidate': args.candidate,
                     'complaint': case['complaint'], 'issuer': case['issuer'], 'family': case['family'],
                     'gold_issue': case['gold_issue'],
                     'required_action': case['required_action'], 'unsupported_claim_to_watch': case['unsupported_claim'],
                     'revision': revision, 'passage_id': passage['id'], 'source_url': passage['url'],
                     'evidence': passage['text'], 'expected_outcome': case['expected_outcome'],
                     'status': status, 'draft': output, 'error': error, 'elapsed_ms': elapsed,
                     'human_review': 'pending', 'reviewer': None, 'claim_decisions': [],
                     'full_pipeline': full, 'full_pipeline_elapsed_ms': full_elapsed})
        print(case['id'], status, round(elapsed), 'ms', flush=True)
    peak_rss = None
    if args.server_pid:
        try:
            for line in Path(f'/proc/{args.server_pid}/status').read_text().splitlines():
                if line.startswith('VmHWM:'):
                    peak_rss = int(line.split()[1])
        except (FileNotFoundError, PermissionError):
            pass
    selection = read_records('evaluation/v1-selection.json')
    run = {'candidate': args.candidate, 'revision': revision, 'revision_note': 'Local file SHA-256; server-loaded bytes are not cryptographically attested', 'runtime_reported': runtime, 'split': args.split,
           'warmup': warmup, 'peak_rss_kib': peak_rss, 'peak_rss_method': 'Linux /proc/PID/status VmHWM, includes runtime and mapped weights',
           'classifier_candidate': selection['default'],
           'classifier_revision': selection['candidates'].get(selection['default'], {}).get('revision'),
           'cases_file_sha256': file_hash(ROOT / 'evaluation' / 'drafting_cases.json'),
           'guidance_file_sha256': file_hash(ROOT / 'data' / 'guidance.json'),
           'review_note': 'Marker-containing output is a deferral, not an automatic success; review every raw response for unsupported claims.',
           'temperature': 0, 'max_tokens': 100, 'prompt': PROMPT, 'cases': rows}
    directory = ROOT / 'runs'
    directory.mkdir(exist_ok=True)
    path = directory / f'drafting-{args.candidate}-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}.json'
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Draft records:', path)


if __name__ == '__main__':
    main()
