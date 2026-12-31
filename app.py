import streamlit as st
from rag import RagChatbot

st.set_page_config(page_title="Air India RAG Assistant")
st.title("Air India RAG Assistant")
st.caption("Answers are grounded in the documents you index.")

@st.cache_resource
def get_bot():
    return RagChatbot()

question = st.text_input("Ask a question")
if st.button("Ask") and question.strip():
    with st.spinner("Retrieving documents and generating an answer..."):
        try:
            answer, hits = get_bot().answer(question)
            st.write(answer)
            with st.expander("Retrieved sources"):
                for _, meta in hits:
                    st.write(f"{meta['source']} — page {meta['page']}")
        except Exception as exc:
            st.error(str(exc))
