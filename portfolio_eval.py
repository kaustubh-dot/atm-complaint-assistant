"""Measure retrieval and end-to-end replies on the portfolio cases."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from sklearn.metrics import f1_score

from evaluate_drafting import WEIGHTS, preflight
from holdout import digest
from local_generation import LocalGenerator, PROMPT
from pipeline import _v1_classifier, triage
from prepare_data import LABELS
from retrieval import BASELINE_CORPUS, MIN_SIMILARITY, PORTFOLIO_CORPUS, rank_passage, retrieve
from starter import read_records
from v3_classifier import load_candidate

ROOT = Path(__file__).resolve().parent
DIRECTORY = 'evaluation/portfolio'
DEVELOPMENT = f'{DIRECTORY}/development-cases.json'
RESERVED = f'{DIRECTORY}/reserved-cases.json'
BASELINE = 'v1-first-curated'
SELECTED = 'deberta-ranked-curated'
WRITERS = ('qwen35-2b', 'qwen25-1.5b')


def retrieval_benchmark(cases, corpus, *, reserved=False):
    rows = []
    # Gold-label retrieval excludes unknown issuer and ambiguous complaints.
    for case in cases:
        if case['issuer'] == 'unknown' or case['gold_issue'] == 'review':
            continue
        first = retrieve(case['issuer'], corpus)
        ranked, score = rank_passage(case['issuer'], corpus, case['text'])
        rows.append({'id': case['id'], 'issuer': case['issuer'], 'acceptable': case['acceptable'],
                     'first': first['id'] if first else None,
                     'ranked_top': ranked['id'] if ranked else None, 'similarity': score})
    answerable = [row for row in rows if row['acceptable']]
    unanswered = [row for row in rows if not row['acceptable']]
    scores = []
    for cutoff in ((MIN_SIMILARITY,) if reserved else (.05, .08, MIN_SIMILARITY, .16, .20, .25)):
        scores.append({'cutoff': cutoff,
                       'hits': sum(r['ranked_top'] in r['acceptable'] and r['similarity'] >= cutoff for r in answerable),
                       'correct_abstentions': sum(r['ranked_top'] is None or r['similarity'] < cutoff for r in unanswered)})
    return {'cases': rows, 'first_hits': sum(r['first'] in r['acceptable'] for r in answerable),
            'first_abstentions': sum(r['first'] is None for r in unanswered),
            'answerable': len(answerable), 'unanswered': len(unanswered), 'cutoff_grid': scores}


def run_profile(cases, corpus, predict, profile, *, generator=None):
    ranked = profile != BASELINE
    case_results = []
    for case in cases:
        start = time.perf_counter()
        result = triage(case['text'], case['issuer'], mode='v3' if ranked else 'v1',
                        candidate='deberta' if ranked else None, classifier=predict,
                        guidance=corpus, retrieval='ranked' if ranked else 'first',
                        curated=generator is None, generator=generator,
                        generator_candidate=profile if generator else None, capture_generation=generator is not None)
        elapsed = (time.perf_counter() - start) * 1000
        passage = next((record for record in corpus if record['id'] == result['passage_id']), None)
        acceptable_source = bool(passage and passage['id'] in case['acceptable']
                                 and passage['issuer'] == case['issuer'] and passage['url'] == result['source_url'])
        # A generated reply requires case-level human judgment; curated text is the passage itself.
        correct_cited = (result['label'] == case['gold_issue'] and result['action'] == 'show_guidance'
                         and acceptable_source and result['generation_status'] == 'curated'
                         and result['draft'] == passage['text'])
        case_results.append({'id': case['id'], 'gold_issue': case['gold_issue'], 'expected_action': case['expected_action'],
                             'acceptable': case['acceptable'], 'issuer': case['issuer'], 'complaint': case['text'],
                             'acceptable_source': acceptable_source, 'correct_cited_reply': correct_cited,
                             'wrong_issuer': bool(passage and passage['issuer'] != case['issuer']),
                             'elapsed_ms': elapsed, 'result': result})
    expected = [r['gold_issue'] for r in case_results]
    predicted = [r['result']['label'] or 'unavailable' for r in case_results]
    answerable = [r for r in case_results if r['expected_action'] == 'show_guidance']
    ambiguous = [r for r in case_results if r['gold_issue'] == 'review']
    unanswered = [r for r in case_results if r['expected_action'] == 'review' and r['gold_issue'] != 'review']
    issuer_cases = [r for r in case_results if r['expected_action'] == 'ask_issuer']
    warm = [r['elapsed_ms'] for r in case_results[1:] if r['result']['action'] != 'unavailable']
    summary = {'macro_f1': float(f1_score(expected, predicted, labels=LABELS, average='macro', zero_division=0)),
               'retrieval_hits': sum(r['acceptable_source'] for r in answerable),
               'correct_cited_replies': sum(r['correct_cited_reply'] for r in answerable) if not generator else None,
               'answerable': len(answerable), 'reviewed': sum(r['result']['action'] == 'review' for r in ambiguous),
               'ambiguous': len(ambiguous),
               'unanswered_reviewed': sum(r['result']['action'] == 'review' for r in unanswered),
               'unanswered': len(unanswered), 'issuer_asked': sum(r['result']['action'] == 'ask_issuer' for r in issuer_cases),
               'issuer_missing': len(issuer_cases), 'wrong_issuer': sum(r['wrong_issuer'] for r in case_results),
               'generated': sum(r['result']['generation_status'] == 'generated' for r in case_results),
               'writer_fallbacks': sum(r['result']['generation_status'] == 'fallback' for r in case_results),
               'unavailable': sum(r['result']['action'] == 'unavailable' for r in case_results),
               'first_case_ms': case_results[0]['elapsed_ms'],
               'median_warm_ms': statistics.median(warm) if warm else None}
    return {'summary': summary, 'cases': case_results}


def predict_or_fail(loader):
    started = time.perf_counter()
    try:
        predictor, revision = loader()
    except (OSError, RuntimeError, ImportError, ValueError) as exc:
        error = f'{type(exc).__name__}: {exc}'
        def predictor(_):
            raise RuntimeError(error)
        revision = None
    return predictor, revision, (time.perf_counter() - started) * 1000


def processor():
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('development', 'reserved'), default='development')
    parser.add_argument('--writers', nargs='*', choices=WRITERS, default=[])
    args = parser.parse_args()
    if args.suite == 'reserved' and args.writers:
        parser.error('The reserved portfolio comparison uses the selected curated reply. Evaluate held-out writers separately.')
    freeze_sha = None
    if args.suite == 'reserved':
        from holdout import FREEZE, require_frozen, reserve
        try:
            require_frozen()
            reserve('portfolio', [BASELINE, SELECTED])
            freeze_sha = digest(FREEZE)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        cases = read_records(RESERVED)['cases']
        dataset = RESERVED
    else:
        dataset = DEVELOPMENT
        cases = read_records(dataset)
    corpus = read_records(PORTFOLIO_CORPUS)
    baseline, v1rev, v1load = predict_or_fail(lambda: (_v1_classifier('unigram-bigram')[1],
        read_records('evaluation/v1-selection.json')['candidates']['unigram-bigram']['revision']))
    selected, v3rev, v3load = predict_or_fail(lambda: load_candidate('deberta'))
    runs = {BASELINE: run_profile(cases, read_records(BASELINE_CORPUS), baseline, BASELINE),
            SELECTED: run_profile(cases, corpus, selected, SELECTED)}
    for writer in args.writers:
        adapter = LocalGenerator(writer)
        try:
            preflight(writer, adapter)
            revision = digest(ROOT / 'models' / WEIGHTS[writer])
            if revision != read_records(f'evaluation/drafting-validation/{writer}.json')['revision']:
                raise ValueError('Local writer weights differ from the validation revision')
        except Exception as exc:
            runs[writer] = {'status': 'untested', 'reason': str(exc)}
            continue
        runs[writer] = run_profile(cases, corpus, selected, writer, generator=adapter)
        runs[writer]['runtime'] = adapter.properties()['build_info']
        runs[writer]['writer_revision'] = revision
    files = (dataset, BASELINE_CORPUS, PORTFOLIO_CORPUS, 'retrieval.py', 'pipeline.py', 'portfolio_eval.py',
             'evaluation/v1-selection.json', 'evaluation/deberta-calibration.json', 'local_generation.py')
    report = {'suite': args.suite, 'machine': {'processor': processor(), 'platform': platform.platform()},
              'inputs_sha256': {name: digest(ROOT / name) for name in files},
              'classifier_revisions': {'v1': v1rev, 'deberta': v3rev},
              'classifier_load_ms': {'v1': v1load, 'deberta': v3load},
              'threshold': read_records('evaluation/deberta-calibration.json')['threshold'],
              'freeze_sha256': freeze_sha, 'retrieval_cutoff': MIN_SIMILARITY, 'writer_prompt': PROMPT,
              'retrieval': retrieval_benchmark(cases, corpus, reserved=args.suite == 'reserved'), 'profiles': runs}
    output = ROOT / DIRECTORY / f'{args.suite}-results.json'
    with output.open('x' if args.suite == 'reserved' else 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write('\n')
    for name, result in runs.items():
        print(name, result.get('summary', result))


if __name__ == '__main__':
    main()
