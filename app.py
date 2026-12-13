import streamlit as st

from pdf_reader import extract_text
from text_processor import create_chunks
from embedding_model import EmbeddingModel
from search_engine import SemanticSearch


st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚"
)

st.title("AI Document Assistant")
st.write("Upload a PDF and explore its content using AI.")


@st.cache_resource
def load_model():
    return EmbeddingModel()


@st.cache_resource
def index_pdf(pdf_bytes):
    from io import BytesIO

    pages = extract_text(BytesIO(pdf_bytes))
    chunks = create_chunks(pages)

    engine = SemanticSearch(load_model())
    engine.index_documents(chunks)

    return engine


uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    try:
        with st.spinner("Analyzing document..."):
            engine = index_pdf(uploaded_file.getvalue())

        if not engine.chunks:
            st.warning("No readable text found.")
        else:
            st.success("Document successfully processed!")

            query = st.text_input("Ask a question")
            top_k = st.slider("Number of results", 1, 10, 3)

            if query.strip():
                results = engine.search(query, top_k)

                for result in results:
                    st.subheader(f"Page {result['page']}")
                    st.caption(
                        f"Similarity: {result['score']:.2f}"
                    )
                    st.write(result["text"])
                    st.divider()

    except Exception as error:
        st.error(f"Unable to process document: {error}")
