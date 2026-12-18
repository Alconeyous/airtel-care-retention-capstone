import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL, hash_embed
from rag import answer_question, build_chunks


ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_store():
    config = json.loads(
        (ROOT / "outputs" / "rag_choice.json").read_text(
            encoding="utf-8"
        )
    )
    kb_dataframe = pd.read_csv(
        ROOT / "data" / "kb_articles.csv",
        dtype=str,
        keep_default_na=False,
    )
    chunks = build_chunks(kb_dataframe, config["strategy"])
    vectors = np.vstack(
        [hash_embed(chunk["text"]) for chunk in chunks]
    )
    return config, chunks, vectors


st.set_page_config(page_title="Airtel Care Console")
st.title("Airtel Care Console")

if "history" not in st.session_state:
    st.session_state.history = []

config, chunks, vectors = load_store()
question = st.text_input("Ask the care desk", key="question")
ask_clicked = st.button("Ask", key="ask")

if ask_clicked:
    decision = guard(question)
    if decision != "allow":
        message = f"Blocked: {decision}"
        st.warning(message)
        outcome = message
    else:
        answer, _ = answer_question(
            question,
            chunks,
            vectors,
            k=int(config["k"]),
            threshold=float(config["threshold"]),
        )
        if answer in (FALLBACK, REFUSAL):
            st.error(answer)
        else:
            st.success(answer)
        outcome = answer
    st.session_state.history.append(
        {"question": question, "outcome": outcome}
    )

for item in st.session_state.history:
    st.sidebar.markdown(
        f"**Q:** {item['question']}\n\n**A:** {item['outcome']}"
    )
    st.sidebar.divider()
