from langchain_community.chat_models import ChatOllama

def build_rag_chain(retriever):

    llm = ChatOllama(
        model="llama3",
        temperature=0,
        num_ctx=8192
    )

    def rag_pipeline(question):
        # Retrieve relevant documents
        docs = retriever.invoke(question)

        # Combine context
        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""You are a helpful assistant answering questions strictly based on the provided document excerpts.

Instructions:
- Answer clearly and completely using ONLY the information in the context below.
- If the answer spans multiple points, use bullet points or a structured format.
- If the answer is not found in the context, say: "The information is not available in the provided document."
- Do NOT make up or infer information beyond what is stated.

Context:
{context}

Question: {question}

Answer:"""

        response = llm.invoke(prompt)

        # Return BOTH answer and docs
        return response.content, docs

    return rag_pipeline
