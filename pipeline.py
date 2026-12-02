"""Shared classification, issuer routing, and evidence workflow."""
import hashlib

from retrieval import BASELINE_CORPUS, PORTFOLIO_CORPUS, retrieve, retrieve_ranked
from starter import classify, read_records


def _v1_classifier(candidate, selection=None):
    # Optional ML dependencies are imported only when V1 is explicitly selected.
    from classifier import CANDIDATES, ROOT, load_model, predict
    if selection is None:
        selection = read_records('evaluation/v1-selection.json')
    if candidate is None:
        candidate = selection.get('default')
    if candidate not in CANDIDATES:
        raise ValueError(f'Unknown V1 candidate: {candidate}')
    from train import dataset_revision
    if selection['dataset_sha256'] != dataset_revision():
        raise RuntimeError('Dataset changed since training; retrain V1')
    expected = selection.get('candidates', {}).get(candidate, {}).get('revision')
    path = ROOT / 'models' / f'v1-{candidate}.joblib'
    if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Model artifact does not match the validation manifest')
    model = load_model(candidate)
    return candidate, lambda text: predict(model, text)


def triage(complaint, issuer, mode='v0', candidate=None, *, guidance=None, classifier=None, generator=None, generator_candidate=None, retrieval='first', curated=False, capture_generation=False):
    """Return a workflow result; injectable classifier returns (label, score)."""
    if retrieval not in ('first', 'ranked'):
        raise ValueError(f'Unknown retrieval mode: {retrieval}')
    if issuer not in ('kotak', 'other', 'unknown'):
        raise ValueError(f'Unknown issuer: {issuer}')
    if mode not in ('v0', 'v1', 'v2', 'v3'):
        raise ValueError(f'Unknown mode: {mode}')
    if mode == 'v0' and candidate not in (None, 'keyword'):
        raise ValueError('Candidate does not belong to V0')
    if mode == 'v1' and candidate not in (None, 'unigram', 'unigram-bigram'):
        raise ValueError('Candidate does not belong to V1')
    if mode == 'v3' and candidate is None:
        try:
            candidate = read_records('evaluation/v3-selection.json').get('default')
        except FileNotFoundError:
            pass
    if mode == 'v3' and candidate is not None:
        from v3_classifier import CANDIDATES
        if candidate not in CANDIDATES:
            raise ValueError('Candidate does not belong to V3')
    if mode in ('v2', 'v3') and (candidate is None if mode == 'v2' else generator_candidate is None):
        try:
            selected_generator = read_records('evaluation/v2-selection.json').get('default')
            if mode == 'v2':
                candidate = selected_generator
            else:
                generator_candidate = selected_generator
        except FileNotFoundError:
            pass
    if mode == 'v2' and candidate not in (None, 'qwen25-1.5b', 'qwen35-2b'):
        raise ValueError('Candidate does not belong to V2')
    candidate = candidate or ('keyword' if mode == 'v0' else None)
    requested_candidate = candidate if mode == 'v2' else generator_candidate
    if mode == 'v3' and generator_candidate not in (None, 'qwen25-1.5b', 'qwen35-2b'):
        raise ValueError('Generator candidate does not belong to V2')
    result = dict(mode=mode, candidate=candidate, label=None, score=None, action='review',
                  passage_id=None, evidence=None, source_url=None, draft=None,
                  generation_status='not_requested', message=None)
    if not complaint.strip():
        result.update(label='review', action='ask_description', message='Describe the ATM problem.')
        return result
    try:
        if classifier is None:
            if mode == 'v0':
                classifier = lambda text: (classify(text), None)
            elif mode == 'v3':
                from v3_classifier import load_candidate
                if candidate is None:
                    raise RuntimeError('No V3 default is selected')
                classifier, revision = load_candidate(candidate)
                result['classifier_revision'] = revision
            else:
                selection = None
                classifier_candidate = candidate if mode == 'v1' else None
                if classifier_candidate is None:
                    selection = read_records('evaluation/v1-selection.json')
                    classifier_candidate = selection.get('default')
                    if mode == 'v1':
                        result['candidate'] = classifier_candidate
                classifier_candidate, classifier = _v1_classifier(classifier_candidate, selection)
                if mode == 'v1':
                    result['candidate'] = classifier_candidate
                else:
                    result['classifier_candidate'] = classifier_candidate
        prediction = classifier(complaint)
        if mode == 'v3' and classifier is not None and 'classifier_revision' in result:
            result['classifier_revision'] = getattr(classifier, 'revision', result['classifier_revision'])
        label, score = prediction[:2]
        if len(prediction) > 2:
            result['scores'] = prediction[2]
        if label not in ('no_cash', 'partial_cash', 'card_retained', 'review'):
            raise ValueError('Classifier returned an invalid label')
    except Exception as exc:
        result.update(action='unavailable', message=f'Classifier unavailable: {type(exc).__name__}: {exc}')
        return result
    result.update(label=label, score=score)
    if label == 'review':
        result['message'] = 'Send this case for manual review.'
    elif issuer == 'unknown':
        result.update(action='ask_issuer', message='Which bank issued your card?')
    else:
        if guidance is None:
            try:
                guidance = read_records(PORTFOLIO_CORPUS if retrieval == 'ranked' else BASELINE_CORPUS)
            except FileNotFoundError:
                guidance = []
        try:
            passage = retrieve_ranked(issuer, guidance, complaint) if retrieval == 'ranked' else retrieve(issuer, guidance)
        except ImportError:
            result.update(action='unavailable', message='Ranked evidence requires the ML dependencies.')
            return result
        if passage:
            result.update(action='show_guidance', passage_id=passage['id'], evidence=passage['text'],
                          source_url=passage['url'], draft=passage['text'], generation_status='curated',
                          message=passage['text'])
        else:
            result['message'] = 'Applicable guidance is missing. Request review.'
    if mode in ('v2', 'v3') and result['action'] == 'show_guidance' and not curated:
        result['generator_candidate'] = requested_candidate
        if requested_candidate is None:
            result['generation_status'] = 'fallback'
            return result
        try:
            if generator is None:
                from local_generation import LocalGenerator
                generator = LocalGenerator(requested_candidate)
            draft = generator.generate(complaint, issuer, result['evidence'], result['label'])
            if capture_generation:
                result['raw_generation'] = draft if isinstance(draft, str) else None
            if not isinstance(draft, str) or not draft.strip() or '<think>' in draft.lower():
                raise ValueError('Empty or invalid generation')
            if 'NEEDS_REVIEW' in draft.upper():
                result.update(action='review', draft=None, generation_status='needs_review',
                              message='Send this case for manual review.')
            else:
                result.update(draft=draft.strip(), generation_status='generated')
        except Exception as exc:
            result.update(draft=result['evidence'], generation_status='fallback')
            if capture_generation:
                result['generation_error'] = f'{type(exc).__name__}: {exc}'
    return result
