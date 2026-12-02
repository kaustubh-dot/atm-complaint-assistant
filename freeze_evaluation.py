"""Record reviewed, fixed inputs before a one-time held-out run."""
import argparse
import json
from datetime import datetime, timezone
from holdout import (
    CLASSIFICATION_FILES, CLASSIFICATION_FREEZE, FILES, FREEZE, ROOT, WRITER_FILES,
    atomic_create_json, digest, mutation_lock, required_files,
)


def verify_writer_weights(file_hashes, review):
    """Match every tested writer's frozen weight file to its reviewed run."""
    for candidate, filename in WRITER_FILES.items():
        if review['summaries'][candidate]['status'] == 'untested':
            continue
        if file_hashes.get(filename) != review['_writer_revisions'].get(candidate):
            raise ValueError(f'{candidate} weights do not match the human-reviewed validation run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classification-only', action='store_true', help='Freeze the issue classifiers without a writer review')
    parser.add_argument('--reviewer', help='Name of the human who reviewed the validation drafts')
    parser.add_argument('--review-notes', help='Human reviewer findings on the validation drafts')
    args = parser.parse_args()
    if args.classification_only:
        try:
            with mutation_lock(ROOT):
                files = {name: digest(ROOT / name) for name in CLASSIFICATION_FILES}
                selection = json.loads((ROOT / 'evaluation/v1-selection.json').read_text(encoding='utf-8'))
                for candidate in ('unigram', 'unigram-bigram'):
                    if files[f'models/v1-{candidate}.joblib'] != selection['candidates'][candidate]['revision']:
                        raise ValueError(f'{candidate} artifact differs from its validation selection')
                from v3_classifier import verify_calibration
                from zeroshot_classifier import CHECKPOINTS
                for checkpoint in CHECKPOINTS.values():
                    calibration = json.loads((ROOT / checkpoint.calibration_path).read_text(encoding='utf-8'))
                    verify_calibration(checkpoint, calibration)
                atomic_create_json(CLASSIFICATION_FREEZE, {
                    'scope': 'classification', 'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
                })
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            parser.error(str(exc))
        print(f'Frozen classification inputs: {CLASSIFICATION_FREEZE}')
        return
    if not args.reviewer or not args.reviewer.strip() or not args.review_notes or not args.review_notes.strip():
        parser.error('Reviewer and review notes must be nonempty')
    with mutation_lock(ROOT):
        for version in ('v1', 'v2', 'v3'):
            selection = json.loads((ROOT / 'evaluation' / f'{version}-selection.json').read_text(encoding='utf-8'))
            if version != 'v2' and not selection.get('default') and selection.get('selection_status') not in ('tied', 'untested'):
                parser.error(f'{version} needs a selected candidate or a finalized no-winner status')
            if version == 'v2' and (selection.get('selection_status') != 'human_reviewed'
                                    or selection.get('human_reviewer') != args.reviewer.strip()):
                parser.error('Record the human adjudication and reviewer in v2-selection.json before freezing')
        from draft_review import verify_review
        try:
            review = verify_review(args.reviewer.strip(), ROOT)
            names = required_files(review, FILES)
            state = {'human_review_completed': True, 'reviewer': args.reviewer.strip(),
                     'review_notes': args.review_notes.strip(), 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                     'files': {name: digest(ROOT / name) for name in names}}
            expected = {**review['source_sha256'], **review['_verified_file_sha256']}
            from portfolio_review import REVIEW_FILE as PORTFOLIO_REVIEW, verified_hashes
            if PORTFOLIO_REVIEW in FILES:
                expected.update(verified_hashes(ROOT))
            if any(state['files'].get(name) != value for name, value in expected.items()):
                raise ValueError('Reviewed inputs changed during the freeze; review them again')
            verify_writer_weights(state['files'], review)
            atomic_create_json(FREEZE, state)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            parser.error(str(exc))
    print(f'Frozen review and inputs: {FREEZE}')


if __name__ == '__main__':
    main()
