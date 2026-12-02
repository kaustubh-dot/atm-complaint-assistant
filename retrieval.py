"""Issuer-filtered passage retrieval for the baseline and portfolio corpus."""

import re

BASELINE_CORPUS = 'data/guidance.json'
PORTFOLIO_CORPUS = 'data/portfolio_guidance.json'

# These procedural requests require case-specific information the corpus lacks.
REFUND_REQUEST = re.compile(
    r"\b(?:when|what date|how (?:long|many days)|exact date|date)\b.{0,70}"
    r"\b(?:refund(?:ed)?|reimburse(?:d|ment)?|reversal|credit(?:ed)?|money back)\b"
    r"|\b(?:refund|reversal|reimbursement)\s+(?:date|timeline|time frame|timing)\b"
    r"|\brefun\w+\b.{0,40}\b(?:when|which date|how long)\b", re.I
)
MIN_SIMILARITY = 0.12
UNINFORMATIVE = {'atm', 'bank', 'card', 'complaint', 'machine', 'transaction', 'withdrawal', 'cash',
                 'branch', 'issue', 'issued', 'issuing', 'send'}
REQUEST = re.compile(
    r'^(?:is|are|do|does|did|can|could|will|would|should)\b'
    r'|\b(?:where|which|how|who|what|when|please|provide|include|want to|need to|tell me|let me know)\b',
    re.I,
)


def eligible_passages(issuer, guidance):
    if issuer not in ('kotak', 'other'):
        return []
    return [record for record in guidance if record['issuer'] == issuer]


def retrieve(issuer, guidance):
    """Return the first passage for the issuer, preserving V0 behavior."""
    return next(iter(eligible_passages(issuer, guidance)), None)


def question_text(complaint):
    # Rank the procedural question instead of the incident narrative when possible.
    if '?' in complaint:
        questions = [part.strip() for part in re.split(r'[.!?;\n]+', complaint.rsplit('?', 1)[0]) if part.strip()]
        if questions:
            return questions[-1]
    sentences = [part.strip() for part in re.split(r'[.!;\n]+', complaint) if part.strip()]
    for sentence in reversed(sentences):
        if REQUEST.search(sentence):
            return sentence
    # Plain incident reports ask for a next step implicitly.
    return 'where to file or report an ATM complaint'


def rank_passage(issuer, guidance, complaint):
    """Return the best eligible TF-IDF match with its cosine score."""
    eligible = eligible_passages(issuer, guidance)
    if not eligible or REFUND_REQUEST.search(complaint):
        return None, 0.0
    from sklearn.feature_extraction.text import TfidfVectorizer

    index = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    features = index.fit_transform([f"{record['heading']} {record['text']} {record.get('terms', '')}" for record in eligible])
    question = question_text(complaint)
    meaningful = {word for word in index.build_tokenizer()(question.lower())
                  if word not in UNINFORMATIVE and word not in index.get_stop_words()}
    query = index.transform([question])
    scores = (features @ query.T).toarray().ravel()
    winner = int(scores.argmax())
    if not any(features[winner, index.vocabulary_[word]] for word in meaningful.intersection(index.vocabulary_)):
        return None, 0.0
    return eligible[winner], float(scores[winner])


def retrieve_ranked(issuer, guidance, complaint, min_similarity=MIN_SIMILARITY):
    passage, score = rank_passage(issuer, guidance, complaint)
    return passage if score >= min_similarity else None
