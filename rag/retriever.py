def get_retriever(vectorstore, selected_doc=None):

    if selected_doc and selected_doc != "All Documents":
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 15,
                "filter": {"source": selected_doc}
            }
        )
    else:
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 15
            }
        )
