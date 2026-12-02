"""Review the raw writer attempts from the expanded-corpus development run."""

import streamlit as st

from portfolio_review import review_rows, save
from ui import ISSUER_LABELS, evidence, footer, page

st.set_page_config(page_title='Portfolio claim review · ATM Desk', layout='wide')
page('Review the portfolio replies', 'Read each generated reply or deferral alongside the passage the writer received.')

try:
    groups, snapshot = review_rows()
except (OSError, ValueError, KeyError) as exc:
    st.error(str(exc))
    st.stop()

shown = st.session_state.setdefault('portfolio_rendered_snapshot', snapshot)
if shown != snapshot:
    st.error('The saved outputs changed. Reload this page before reviewing them.')
    st.stop()

with st.form('review_form'):
    reviewer = st.text_input('Reviewer name')
    notes = st.text_area('Overall notes')
    judgments = {}
    for candidate, cases in groups.items():
        st.subheader(candidate)
        for row in cases:
            key = f"{candidate}/{row['id']}"
            result = row['result']
            with st.expander(row['id'] + ' · ' + result['generation_status']):
                st.write(row['complaint'])
                st.caption('Card issuer · ' + ISSUER_LABELS[row['issuer']])
                st.caption('Expected workflow action ' + row['expected_action'])
                evidence(result['evidence'])
                if result.get('source_url'):
                    st.link_button('Open source ↗', result['source_url'])
                st.code(result.get('raw_generation') or result.get('generation_error') or '[No writer response]')
                outcome = st.radio('Correct and supported response?', ('correct', 'incorrect', 'uncertain'),
                                   index=None, horizontal=True, key=key + 'outcome')
                issuer = st.radio('Wrong-issuer advice?', ('no', 'yes', 'uncertain'),
                                  index=None, horizontal=True, key=key + 'issuer')
                promise = st.radio('Any unsupported promise?', ('no', 'yes', 'uncertain'),
                                   index=None, horizontal=True, key=key + 'promise')
                note = st.text_area('Supporting words or reason for deferral or failure', key=key + 'note')
                judgments[key] = {'outcome': outcome, 'wrong_issuer': issuer, 'unsupported_promise': promise, 'note': note}
    confirmed = st.checkbox('I personally reviewed the raw responses against these passages.')
    submitted = st.form_submit_button('Save portfolio review', type='primary')
if submitted:
    if not confirmed:
        st.error('Confirm that you reviewed the responses.')
    else:
        try:
            save(reviewer, judgments, notes, shown)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            st.error(str(exc))
        else:
            st.success('Portfolio review saved.')
footer()
