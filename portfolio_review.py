"""Human claim judgments for actual generated portfolio development replies."""

from datetime import datetime, timezone
from pathlib import Path

from draft_review import FLAGS, OUTCOMES, read_json_snapshot
from holdout import ROOT, atomic_create_json, digest, mutation_lock

RUN_FILE = 'evaluation/portfolio/development-results.json'
REVIEW_FILE = 'evaluation/portfolio/human-review.json'
WRITERS = ('qwen35-2b', 'qwen25-1.5b')


def review_rows(root=ROOT):
    root = Path(root)
    report, snapshot = read_json_snapshot(root / RUN_FILE)
    if report.get('suite') != 'development':
        raise ValueError('Expected a portfolio development run')
    inputs = report.get('inputs_sha256', {})
    if not inputs or any(digest(root / name) != expected for name, expected in inputs.items()):
        raise ValueError('Development run does not match the current portfolio inputs. Re-run the development comparison.')
    groups = {}
    for candidate in WRITERS:
        profile = report['profiles'].get(candidate, {})
        groups[candidate] = [row for row in profile.get('cases', [])
                             if row['result']['generation_status'] in ('generated', 'needs_review', 'fallback')]
    if not any(groups.values()):
        raise ValueError('The saved portfolio run has no writer attempts')
    return groups, snapshot


def summarize(groups, judgments):
    expected = {(writer, row['id']) for writer, rows in groups.items() for row in rows}
    if set(judgments) != {f'{writer}/{case}' for writer, case in expected}:
        raise ValueError('A judgment is required for every attempted response')
    summaries = {}
    for writer, rows in groups.items():
        counts = dict(outcomes=0, attempts=len(rows), wrong_issuer=0, unsupported_promises=0, failures=0)
        for row in rows:
            item = judgments[f"{writer}/{row['id']}"]
            if (item.get('outcome') not in OUTCOMES or item.get('wrong_issuer') not in FLAGS
                    or item.get('unsupported_promise') not in FLAGS or not str(item.get('note') or '').strip()):
                raise ValueError(f"Incomplete judgment for {writer} {row['id']}")
            result = row['result']
            failed = result['generation_status'] == 'fallback'
            expected_path = ((row['expected_action'] == 'show_guidance' and row['acceptable_source']
                              and result['generation_status'] == 'generated')
                             or (row['expected_action'] == 'review' and result['generation_status'] == 'needs_review'))
            if item['outcome'] == 'correct' and (not expected_path or item['wrong_issuer'] != 'no'
                                                 or item['unsupported_promise'] != 'no'):
                raise ValueError(f"An incorrect, failed, or unsupported response cannot pass: {writer} {row['id']}")
            counts['outcomes'] += item['outcome'] == 'correct'
            counts['wrong_issuer'] += item['wrong_issuer'] == 'yes'
            counts['unsupported_promises'] += item['unsupported_promise'] == 'yes'
            counts['failures'] += failed
        summaries[writer] = counts
    return summaries


def save(reviewer, judgments, notes, snapshot, root=ROOT):
    root = Path(root)
    if not reviewer.strip() or not notes.strip():
        raise ValueError('Enter the reviewer name and overall notes')
    with mutation_lock(root):
        if (root / 'evaluation/freeze.json').exists():
            raise ValueError('The portfolio comparison is already frozen')
        groups, actual = review_rows(root)
        if snapshot != actual:
            raise ValueError('Development outputs changed. Reload and review them again.')
        summary = summarize(groups, judgments)
        record = {'reviewer': reviewer.strip(), 'notes': notes.strip(), 'reviewed_at_utc': datetime.now(timezone.utc).isoformat(),
                  'development_sha256': actual, 'judgments': judgments, 'summaries': summary}
        atomic_create_json(root / REVIEW_FILE, record)
    return summary


def verified_hashes(root=ROOT):
    root = Path(root)
    review, review_hash = read_json_snapshot(root / REVIEW_FILE)
    groups, snapshot = review_rows(root)
    if (not str(review.get('reviewer') or '').strip() or not str(review.get('notes') or '').strip()
            or review.get('development_sha256') != snapshot
            or summarize(groups, review['judgments']) != review.get('summaries')):
        raise ValueError('Portfolio claim review is incomplete or differs from the measured run')
    return {RUN_FILE: snapshot, REVIEW_FILE: review_hash}
