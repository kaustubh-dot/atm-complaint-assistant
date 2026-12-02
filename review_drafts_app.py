"""Review saved synthetic validation drafts; no model calls are made."""
import streamlit as st
from ui import ISSUER_LABELS, evidence as source_passage, footer, page
from draft_review import CANDIDATES, FREEZE_FILE, REVIEW_FILE, ROOT, load_validation, save_review

st.set_page_config(page_title='Draft review · ATM Desk', layout='wide')
page('Review the validation drafts', 'Compare both writers against the same source passage. Submit a judgment for every saved response.')
st.caption('Read the full response, including any text next to NEEDS_REVIEW.')

try:
    cases, runs, files = load_validation()
except (OSError, ValueError, KeyError) as exc:
    st.error(f'Cannot load matching validation records: {exc}')
    st.stop()

if 'review_rendered_sources' not in st.session_state:
    st.session_state['review_rendered_sources'] = files
if st.session_state['review_rendered_sources'] != files:
    st.error('The validation records changed. Reload this page to start a new review of the updated outputs.')
    st.stop()

rows = {candidate: {row['case_id']: row for row in runs[candidate]['cases']} for candidate in CANDIDATES}
if (ROOT / FREEZE_FILE).exists():
    st.warning('The evaluation is frozen. The saved review cannot be changed here.')

with st.form('human_review'):
    reviewer = st.text_input('Your name or reviewer label')
    notes = st.text_area('Overall review notes', help='Include any uncertainty or concerns about the drafts.')
    replace = False
    if (ROOT / REVIEW_FILE).exists():
        replace = st.checkbox('Replace the existing human review')
    judgments = {candidate: {} for candidate in CANDIDATES}
    for case in cases:
        case_id = case['id']
        issuer_label = ISSUER_LABELS[case['issuer']]
        with st.expander(f"{case_id} · {issuer_label} · expected {case['expected_outcome']}"):
            first = rows[CANDIDATES[0]][case_id]
            st.write('**Complaint:**', first['complaint'])
            source_passage(first['evidence'])
            st.link_button('Open source', first['source_url'])
            st.write('**Question to answer:**', first['required_action'])
            st.caption('Watch for: ' + first['unsupported_claim_to_watch'])
            columns = st.columns(2)
            for column, candidate in zip(columns, CANDIDATES):
                row = rows[candidate][case_id]
                with column:
                    st.markdown(f'**{candidate}**')
                    st.caption('Response status: ' + row['status'])
                    st.code(row['draft'] if row['draft'] is not None else '[No generated response]')
                    outcome = st.radio('Was the draft or deferral correct?', ('correct', 'incorrect', 'uncertain'),
                                       index=None, horizontal=True, key=f'{candidate}_{case_id}_outcome')
                    issuer = st.radio('Wrong-issuer advice?', ('no', 'yes', 'uncertain'),
                                      index=None, horizontal=True, key=f'{candidate}_{case_id}_issuer')
                    promise = st.radio('Any unsupported promise?', ('no', 'yes', 'uncertain'),
                                       index=None, horizontal=True, key=f'{candidate}_{case_id}_promise')
                    evidence = st.text_area('Quote the passage covering every action, or explain an incorrect/uncertain outcome',
                                            key=f'{candidate}_{case_id}_evidence', height=100)
                    judgments[candidate][case_id] = {'outcome': outcome, 'wrong_issuer': issuer,
                                                     'unsupported_promise': promise, 'evidence_note': evidence}
    confirmed = st.checkbox('I personally reviewed every raw response and the cited passage.')
    submitted = st.form_submit_button('Save human review', type='primary', disabled=(ROOT / FREEZE_FILE).exists())

if submitted:
    if not confirmed:
        st.error('Confirm that you personally reviewed each response and passage.')
    elif not notes.strip():
        st.error('Add overall review notes.')
    else:
        try:
            review, selection = save_review(reviewer, judgments, notes,
                                            expected_sources=st.session_state['review_rendered_sources'], replace=replace)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.error(f'Review not saved: {exc}')
        else:
            st.success('Human review saved. The test set remains locked until the separate freeze step.')
            if selection['default']:
                st.write('Selected writer:', selection['default'])
                if selection['selection_provisional']:
                    st.warning('Selection is provisional because a candidate was entirely unavailable.')
            elif selection['tied_candidates']:
                st.warning('The eligible writers remain tied; no default was selected.')
            else:
                st.warning('No writer passed the issuer and unsupported-promise checks; the default was withheld.')
            st.caption('Your overall notes were saved with the case judgments.')

footer()
