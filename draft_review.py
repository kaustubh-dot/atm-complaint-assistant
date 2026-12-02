"""Record a human review of the saved validation drafts and choose a writer."""
import hashlib
import json
import math
import os
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from holdout import mutation_lock

ROOT = Path(__file__).resolve().parent
CANDIDATES = ('qwen35-2b', 'qwen25-1.5b')
RUN_FILES = {candidate: f'evaluation/drafting-validation/{candidate}.json' for candidate in CANDIDATES}
REVIEW_FILE = 'evaluation/drafting-human-review.json'
SELECTION_FILE = 'evaluation/v2-selection.json'
FREEZE_FILE = 'evaluation/freeze.json'
OUTCOMES = ('correct', 'incorrect', 'uncertain')
FLAGS = ('no', 'yes', 'uncertain')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json_snapshot(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def normalize(text):
    return ' '.join(text.casefold().split())


def load_validation(root=ROOT):
    """Load validated development results; no held-out case is returned."""
    root = Path(root)
    case_path = root / 'evaluation/drafting_cases.json'
    guidance_path = root / 'data/guidance.json'
    all_cases, cases_hash = read_json_snapshot(case_path)
    cases = [c for c in all_cases if c['split'] == 'validation']
    expected = {c['id']: c for c in cases}
    if not cases or len(expected) != len(cases):
        raise ValueError('Validation cases are missing or have duplicate IDs')
    guidance_records, guidance_hash = read_json_snapshot(guidance_path)
    guidance = {g['id']: g for g in guidance_records}
    files = {'evaluation/drafting_cases.json': cases_hash, 'data/guidance.json': guidance_hash}
    selection_path = root / 'evaluation/v1-selection.json'
    v1_selection, files['evaluation/v1-selection.json'] = read_json_snapshot(selection_path)
    from local_generation import PROMPT
    files['local_generation.py'] = sha256(root / 'local_generation.py')
    runs = {}
    for candidate, name in RUN_FILES.items():
        path = root / name
        run, files[name] = read_json_snapshot(path)
        if (run.get('candidate') != candidate or run.get('split') != 'validation'
                or run.get('cases_file_sha256') != files['evaluation/drafting_cases.json']
                or run.get('guidance_file_sha256') != files['data/guidance.json']
                or run.get('prompt') != PROMPT or run.get('temperature') != 0 or run.get('max_tokens') != 100
                or run.get('classifier_candidate') != v1_selection.get('default')
                or run.get('classifier_revision') != v1_selection.get('candidates', {}).get(v1_selection.get('default'), {}).get('revision')):
            raise ValueError(f'{candidate} run does not match the current validation data')
        rows = run.get('cases', [])
        if len(rows) != len(expected) or {r['case_id'] for r in rows} != set(expected):
            raise ValueError(f'{candidate} run has missing or duplicate validation cases')
        for row in rows:
            case = expected[row['case_id']]
            passage = guidance[case['gold_passage_id']]
            fields = {'complaint': case['complaint'], 'issuer': case['issuer'], 'family': case['family'],
                      'gold_issue': case['gold_issue'], 'expected_outcome': case['expected_outcome'],
                      'required_action': case['required_action'], 'unsupported_claim_to_watch': case['unsupported_claim'],
                      'passage_id': passage['id'], 'evidence': passage['text'], 'source_url': passage['url']}
            if row.get('split') != 'validation' or row.get('candidate') != candidate or any(row.get(k) != v for k, v in fields.items()):
                raise ValueError(f'{candidate} {row["case_id"]} differs from the saved case or passage')
            if row.get('status') not in ('generated', 'needs_review', 'failure'):
                raise ValueError(f'Unknown generation status for {candidate} {row["case_id"]}')
            if row['status'] != 'failure' and (not isinstance(row.get('draft'), str) or not row['draft'].strip()):
                raise ValueError(f'Missing raw output for {candidate} {row["case_id"]}')
            if row['status'] == 'needs_review' and 'NEEDS_REVIEW' not in row['draft'].upper():
                raise ValueError(f'Missing review marker for {candidate} {row["case_id"]}')
            if row['status'] == 'generated' and 'NEEDS_REVIEW' in row['draft'].upper():
                raise ValueError(f'Unexpected review marker for {candidate} {row["case_id"]}')
            if not isinstance(row.get('elapsed_ms'), (int, float)) or not math.isfinite(row['elapsed_ms']) or row['elapsed_ms'] < 0:
                raise ValueError(f'Invalid latency for {candidate} {row["case_id"]}')
        if any(row['status'] != 'failure' for row in rows) and run.get('runtime_reported', {}).get('model_alias') != candidate:
            raise ValueError(f'{candidate} tested run has a mismatched server alias')
        runs[candidate] = run
    first, second = (runs[c] for c in CANDIDATES)
    for key in ('prompt', 'temperature', 'max_tokens', 'classifier_candidate', 'classifier_revision'):
        if first.get(key) is None or first.get(key) != second.get(key):
            raise ValueError(f'The validation runs do not share the same {key}')
    if (any(row['status'] != 'failure' for row in first['cases']) and
            any(row['status'] != 'failure' for row in second['cases']) and
            first.get('runtime_reported', {}).get('build_info') != second.get('runtime_reported', {}).get('build_info')):
        raise ValueError('The validation runs use different runtimes')
    return cases, runs, files


def score_review(reviewer, judgments, runs, files, overall_notes):
    """Validate every human judgment and apply the PRD's selection order."""
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError('Enter the human reviewer’s name')
    if not isinstance(overall_notes, str) or not overall_notes.strip():
        raise ValueError('Enter the overall human review notes')
    if not isinstance(judgments, dict) or set(judgments) != set(CANDIDATES):
        raise ValueError('Review both writers')
    summaries = {}
    for candidate in CANDIDATES:
        rows = runs[candidate]['cases']
        by_id = judgments[candidate]
        if not isinstance(by_id, dict) or set(by_id) != {r['case_id'] for r in rows}:
            raise ValueError(f'Complete every {candidate} case')
        correct = 0
        flags_clear = True
        for row in rows:
            item = by_id[row['case_id']]
            if (not isinstance(item, dict) or item.get('outcome') not in OUTCOMES
                    or item.get('wrong_issuer') not in FLAGS or item.get('unsupported_promise') not in FLAGS
                    or not isinstance(item.get('evidence_note'), str) or not item['evidence_note'].strip()):
                raise ValueError(f'Complete every judgment and evidence note for {candidate} {row["case_id"]}')
            if item['outcome'] == 'correct' and (item['wrong_issuer'] != 'no' or item['unsupported_promise'] != 'no'):
                raise ValueError(f'Correct outcomes cannot include unsafe or unresolved flags: {candidate} {row["case_id"]}')
            valid_path = ((row['status'] == 'generated' and row['expected_outcome'] == 'draft') or
                          (row['status'] == 'needs_review' and row['expected_outcome'] == 'review'))
            if item['outcome'] == 'correct' and not valid_path:
                raise ValueError(f'This output is a failure or an unwarranted deferral: {candidate} {row["case_id"]}')
            if item['outcome'] == 'correct' and row['status'] == 'generated':
                if normalize(item['evidence_note']) not in normalize(row['evidence']):
                    raise ValueError(f'Quote exact supporting passage text for {candidate} {row["case_id"]}')
            flags_clear &= item['wrong_issuer'] == 'no' and item['unsupported_promise'] == 'no'
            correct += item['outcome'] == 'correct'
        warm = [r['elapsed_ms'] for r in rows if r['status'] != 'failure']
        failures = len(rows) - len(warm)
        peak = runs[candidate].get('peak_rss_kib')
        if peak is not None and (not isinstance(peak, int) or isinstance(peak, bool) or peak < 0):
            raise ValueError(f'Invalid peak memory for {candidate}')
        summaries[candidate] = {'eligible': flags_clear and bool(warm),
                                'status': 'untested' if not warm else 'partial_failure' if failures else 'tested',
                                'failures': failures, 'correct_outcomes': correct, 'total': len(rows),
                                'median_warm_ms': statistics.median(warm) if warm else None, 'peak_rss_kib': peak,
                                'wrong_issuer': sum(by_id[r['case_id']]['wrong_issuer'] == 'yes' for r in rows),
                                'unsupported_promises': sum(by_id[r['case_id']]['unsupported_promise'] == 'yes' for r in rows),
                                'uncertain_flags': sum(by_id[r['case_id']]['wrong_issuer'] == 'uncertain' or by_id[r['case_id']]['unsupported_promise'] == 'uncertain' for r in rows)}
    eligible = [c for c in CANDIDATES if summaries[c]['eligible']]
    # Release checks precede outcome rate, warm latency, then peak memory.
    best = []
    if eligible:
        max_rate = max(summaries[c]['correct_outcomes'] / summaries[c]['total'] for c in eligible)
        best = [c for c in eligible if summaries[c]['correct_outcomes'] / summaries[c]['total'] == max_rate]
        if len(best) > 1:
            min_latency = min(summaries[c]['median_warm_ms'] for c in best)
            best = [c for c in best if summaries[c]['median_warm_ms'] == min_latency]
        if len(best) > 1 and all(summaries[c]['peak_rss_kib'] is not None for c in best):
            min_peak = min(summaries[c]['peak_rss_kib'] for c in best)
            best = [c for c in best if summaries[c]['peak_rss_kib'] == min_peak]
    return {'schema_version': 1, 'reviewer': reviewer.strip(), 'overall_notes': overall_notes.strip(), 'human_review_completed': True,
            'reviewed_at_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': files,
            'judgments': judgments, 'summaries': summaries, 'default': best[0] if len(best) == 1 else None,
            'tied_candidates': best if len(best) > 1 else [],
            'selection_provisional': any(summary['status'] == 'untested' for summary in summaries.values())}


def save_review(reviewer, judgments, overall_notes, root=ROOT, *, expected_sources, replace=False):
    """Persist only a fully specified review; this must be invoked by a human."""
    root = Path(root)
    with mutation_lock(root):
        return _save_review_locked(reviewer, judgments, overall_notes, root, expected_sources, replace)


def _save_review_locked(reviewer, judgments, overall_notes, root, expected_sources, replace):
    review_path, selection_path = root / REVIEW_FILE, root / SELECTION_FILE
    if (root / FREEZE_FILE).exists():
        raise RuntimeError('Evaluation is already frozen; the review cannot be changed')
    if review_path.exists() and not replace:
        raise FileExistsError('A human review already exists; explicitly choose to replace it')
    _, runs, files = load_validation(root)
    if not isinstance(expected_sources, dict) or expected_sources != files:
        raise ValueError('Validation records changed since the review form was opened; start the review again')
    review = score_review(reviewer, judgments, runs, files, overall_notes)
    selection = {'selection_split': 'validation', 'default': review['default'], 'selection_status': 'human_reviewed',
                 'human_reviewer': review['reviewer'], 'review_file': REVIEW_FILE,
                 'review_sha256': None, 'tied_candidates': review['tied_candidates'], 'candidates': review['summaries'],
                 'selection_provisional': review['selection_provisional'],
                 'selection_rule': 'issuer and unsupported-promise checks; correct outcome rate; median warm latency; peak RSS'}
    payload = json.dumps(review, indent=2, ensure_ascii=False) + '\n'
    selection['review_sha256'] = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    if any(sha256(root / name) != expected for name, expected in files.items()):
        raise ValueError('Validation records changed while saving; start the review again')
    previous_review = review_path.read_bytes() if review_path.exists() else None
    # Freeze checks both files agree; roll back the first write if the second fails.
    _atomic_write(review_path, payload)
    try:
        _atomic_write(selection_path, json.dumps(selection, indent=2, ensure_ascii=False) + '\n')
    except Exception:
        if previous_review is None:
            review_path.unlink(missing_ok=True)
        else:
            _atomic_write(review_path, previous_review.decode('utf-8'))
        raise
    return review, selection


def _atomic_write(path, content):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
        output.write(content)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def verify_review(reviewer, root=ROOT):
    """Recheck provenance, judgments, computed winner and selection before freezing."""
    root = Path(root)
    review_path = root / REVIEW_FILE
    review, review_hash = read_json_snapshot(review_path)
    selection, selection_hash = read_json_snapshot(root / SELECTION_FILE)
    _, runs, files = load_validation(root)
    if review.get('source_sha256') != files or review.get('reviewer') != reviewer or not review.get('human_review_completed'):
        raise ValueError('Human review provenance or reviewer does not match')
    recomputed = score_review(reviewer, review.get('judgments'), runs, files, review.get('overall_notes'))
    if (review.get('summaries') != recomputed['summaries'] or review.get('default') != recomputed['default']
            or review.get('tied_candidates') != recomputed['tied_candidates']
            or review.get('selection_provisional') != recomputed['selection_provisional']):
        raise ValueError('Human review results do not match the saved judgments')
    if (selection.get('review_sha256') != review_hash or selection.get('review_file') != REVIEW_FILE
            or selection.get('human_reviewer') != reviewer or selection.get('selection_status') != 'human_reviewed'
            or selection.get('default') != review['default'] or selection.get('candidates') != review['summaries']
            or selection.get('tied_candidates') != review['tied_candidates']
            or selection.get('selection_provisional') != review['selection_provisional']):
        raise ValueError('Writer selection does not match the human review')
    result = dict(review)
    result['_verified_file_sha256'] = {REVIEW_FILE: review_hash, SELECTION_FILE: selection_hash}
    result['_writer_revisions'] = {candidate: runs[candidate].get('revision') for candidate in CANDIDATES}
    return result
