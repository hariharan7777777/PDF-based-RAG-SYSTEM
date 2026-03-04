import os
import streamlit as st

from loader import load_pdf
from splitter import split_documents
from embeddings import get_embeddings
from vectorstore import create_vectorstore
from retriever import get_retriever
from chain import build_rag_chain


st.set_page_config(page_title="Multi-Document RAG Assistant")
st.title("📄 Multi-Document RAG Assistant")


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PDF_PATHS = [
    os.path.join(BASE_DIR, "1 Project Red Fox CIM.pdf"),
    os.path.join(BASE_DIR, "1.1.2.1 Project Viking_CIM.pdf"),
]


@st.cache_resource
def setup_vectorstore():
    try:
        all_documents = []

        for path in PDF_PATHS:
            docs = load_pdf(path)

            for doc in docs:
                doc.metadata["source"] = os.path.basename(path)

            all_documents.extend(docs)

        chunks = split_documents(all_documents)
        embeddings = get_embeddings()
        vectorstore = create_vectorstore(chunks, embeddings)

        return vectorstore

    except Exception as e:
        st.error(f"Error during RAG setup: {str(e)}")
        st.stop()


# 🔥 Build vectorstore once
vectorstore = setup_vectorstore()


# ✅ Document Selector
doc_choice = st.selectbox(
    "Select Document Scope",
    [
        "All Documents",
        "1 Project Red Fox CIM.pdf",
        "1.1.2.1 Project Viking_CIM.pdf"
    ]
)


question = st.text_input("Ask a question about the documents:")


if question:
    with st.spinner("Generating answer..."):
        try:
            # 🔥 Dynamic retriever
            retriever = get_retriever(vectorstore, doc_choice)

            # 🔥 Build chain dynamically
            rag_chain = build_rag_chain(retriever)

            answer, docs = rag_chain(question)

            st.markdown("### Answer")
            st.write(answer)

            st.markdown("### Sources")

            for doc in docs:
                page_number = doc.metadata.get("page")
                source_name = doc.metadata.get("source", "Unknown")

                page_display = page_number + 1 if isinstance(page_number, int) else "N/A"

                st.write(f"📄 **Document:** {source_name}")
                st.write(f"📄 **Page:** {page_display}")
                st.write(doc.page_content[:300] + "...")
                st.write("---")

        except Exception as e:
            st.error(f"Error generating response: {str(e)}")