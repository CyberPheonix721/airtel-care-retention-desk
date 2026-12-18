"""Part E4: the care console, a small offline Streamlit app.

Run locally from the repository root:  streamlit run app.py
It needs no key and no network, and creates no public address.
"""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store

CHOICE_PATH = "outputs/rag_choice.json"


@st.cache_resource
def load_assistant():
    """Read the chosen retrieval configuration and build its chunk store once per app session."""
    with open(CHOICE_PATH, encoding="utf-8") as f:
        choice = json.load(f)
    return choice, build_store(choice["strategy"])


choice, store = load_assistant()
if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel care desk assistant")
st.caption("Answers come only from the help-centre articles (configuration: %s chunks, k = %d, threshold %.2f)."
           % (choice["strategy"], choice["k"], choice["threshold"]))

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: %s" % decision
        st.warning(outcome)
    else:
        outcome = answer(store, question, choice["k"], choice["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.header("History")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
