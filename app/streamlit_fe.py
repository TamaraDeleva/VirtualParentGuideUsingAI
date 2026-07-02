import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent)
)

import streamlit as st
import session_inputs as sein

st.title("Virtual Guide for Parents")

question = st.text_input(
    "Describe your concern about your child"
)

if st.button("Ask"):

    response = sein.evaluate_session_data(
        question
    )

    st.write(response)