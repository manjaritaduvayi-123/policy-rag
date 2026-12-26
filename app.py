import streamlit as st
from rag import PolicyQA

st.title("Payment Policy Q&A Assistant")


@st.cache_resource
def load():
    return PolicyQA()


qa = load()
question = st.text_input("Ask a question about the policies")
if question:
    reply, sources = qa.answer(question)
    st.write(reply)
    for c in sources:
        with st.expander(f"Source: {c['source']}"):
            st.write(c["text"])
