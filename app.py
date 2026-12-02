"""Local Streamlit interface for synthetic ATM complaint triage."""
import streamlit as st

from pipeline import triage
from starter import read_records
from ui import decision, evidence, footer, page, section

st.set_page_config(page_title='ATM Desk', layout='wide')
page('ATM complaint triage', 'Identify the issue, confirm the card issuer, and prepare a reply you can check against its source.')

MODES = {
    'V0 · Keyword baseline': 'v0',
    'V1 · Trained classifier': 'v1',
    'V2 · Local drafting': 'v2',
    'V3 · Zero-shot classifier': 'v3',
}
CHOICES = {
    'v0': ['keyword'],
    'v1': ['unigram', 'unigram-bigram'],
    'v2': ['qwen35-2b', 'qwen25-1.5b'],
    'v3': ['deberta', 'jev', 'clef-flash'],
}
LABELS = {'no_cash': 'No cash dispensed', 'partial_cash': 'Partial cash dispensed',
          'card_retained': 'Card retained', 'review': 'Needs review'}
ISSUERS = {'Not sure': 'unknown', 'Kotak': 'kotak', 'Another bank': 'other'}


def selected_default(version, options):
    if version == 'v0':
        return options[0]
    try:
        value = read_records(f'evaluation/{version}-selection.json').get('default')
        return value if value in options else None
    except (FileNotFoundError, ValueError):
        return None


intake, response = st.columns([1.04, 1], gap='large')

with intake, st.container(key='intake'):
    section('Case intake')
    settings, candidate_settings = st.columns(2, gap='small')
    mode_label = settings.selectbox('Mode', list(MODES))
    mode = MODES[mode_label]
    options = CHOICES[mode] if mode == 'v0' else [None, *CHOICES[mode]]
    default = selected_default(mode, options)
    candidate = candidate_settings.selectbox('Candidate', options, index=options.index(default), key=f'candidate_{mode}',
                             format_func=lambda value: 'Choose a candidate' if value is None else value)
    generator_candidate = None
    complaint = st.text_area('Complaint', placeholder='I requested ₹5,000, but the ATM gave me ₹3,000. Where should I report it?', key='complaint', height=124)
    issuer_label = st.selectbox('Who issued the card?', list(ISSUERS))
    issuer = ISSUERS[issuer_label]
    synthetic = False
    if mode == 'v3' and candidate == 'jev':
        if st.session_state.get('jev_consent_text') != complaint:
            st.session_state['jev_consent_text'] = complaint
            st.session_state['jev_confirm'] = False
        synthetic = st.checkbox('I confirm this complaint is synthetic and may be sent to TypeSafe Jev.', key='jev_confirm')

    run_control = st.container()
    with st.expander('Evidence settings'):
        retrieval_mode = st.selectbox('Source lookup', ('first', 'ranked'),
                                      format_func=lambda value: {'first': 'Original issuer guidance', 'ranked': 'Ranked ATM guidance'}[value])
        curated = st.checkbox('Use the cited passage as the reply', value=True) if retrieval_mode == 'ranked' and mode in ('v2', 'v3') else False
        if mode == 'v3' and not curated:
            generators = [None, *CHOICES['v2']]
            generator_default = selected_default('v2', generators)
            generator_candidate = st.selectbox('Drafting candidate', generators,
                                               index=generators.index(generator_default),
                                               format_func=lambda value: 'Use saved default or curated fallback' if value is None else value)


    context = (complaint, issuer, mode, candidate, generator_candidate, synthetic, retrieval_mode, curated)
    no_candidate = mode != 'v0' and candidate is None
    if no_candidate:
        st.info('Choose a candidate to run this mode.')
    if run_control.button('Run triage', type='primary', disabled=(no_candidate or (mode == 'v3' and candidate == 'jev' and not synthetic))):
        try:
            with st.spinner('Analyzing complaint…'):
                outcome = triage(complaint, issuer, mode, candidate,
                                 generator_candidate=generator_candidate, synthetic=synthetic,
                                 retrieval=retrieval_mode, curated=curated)
        except ValueError as exc:
            outcome = {'action': 'unavailable', 'label': None, 'message': str(exc)}
        st.session_state['last_result'] = outcome
        st.session_state['last_context'] = context
        st.session_state['draft_saved'] = outcome.get('draft') or ''
        st.session_state.pop('draft_widget', None)

with response, st.container(key='response'):
    section('Case response')
    result = st.session_state.get('last_result')
    if result and st.session_state.get('last_context') != context:
        decision('Inputs changed', 'Run triage to refresh the response for this case.', 'Awaiting a new run')
    elif not result:
        decision('Awaiting a complaint', 'The issue, next step, and supporting passage will appear here.', 'No case analyzed')
    else:
        label = LABELS.get(result.get('label'), 'Unavailable')
        action = result['action']
        score = result.get('score')
        meta = f"{mode.upper()} / {result.get('candidate') or candidate or 'default'}"
        if score is not None:
            meta += f' · Model score {score:.3f}'
        decision(label, {
            'show_guidance': 'Guidance found for the confirmed issuer.',
            'ask_issuer': 'Confirm who issued the card to find the applicable guidance.',
            'ask_description': 'Enter a synthetic complaint to begin.',
            'review': 'Send this case to an intern for review.',
            'unavailable': 'The selected model could not run.',
        }[action], meta)
        if action == 'unavailable':
            st.error(result.get('message', 'The selected mode is unavailable.'))
            st.info('Choose another candidate or the V0 baseline.')
        elif action in ('ask_description', 'review'):
            st.warning(result['message'])
        elif action == 'ask_issuer':
            st.info(result['message'])
        if result.get('evidence'):
            evidence(result['evidence'])
            if result.get('source_url'):
                st.link_button('Open source ↗', result['source_url'])
            st.caption(f"Passage: {result['passage_id']}")
        if result.get('draft') is not None:
            if 'draft_widget' not in st.session_state:
                st.session_state['draft_widget'] = st.session_state.get('draft_saved', '')
            def save_draft():
                st.session_state['draft_saved'] = st.session_state['draft_widget']
            st.text_area('Editable draft', key='draft_widget', height=120, on_change=save_draft)
        path = result.get('generation_status')
        if path and path != 'not_requested':
            st.caption('Response path: ' + {'curated': 'curated guidance', 'generated': 'local model draft',
                                          'fallback': 'curated fallback', 'needs_review': 'sent for review'}.get(path, path))
footer()
