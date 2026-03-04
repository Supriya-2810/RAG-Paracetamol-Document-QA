import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import HuggingFacePipeline

st.set_page_config(page_title="Paracetamol RAG QA", layout="wide")
st.title("📄 Paracetamol Document Question Answering (RAG)")

@st.cache_resource
def setup_rag():
    # Load PDF
    loader = PyPDFLoader("paracetamol.pdf")
    docs = loader.load()

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Vector Store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # LLM
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_length=512
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    return retriever, llm


with st.spinner("Loading models... please wait ⏳"):
    retriever, llm = setup_rag()

question = st.text_input("Ask a question from the document:")

if st.button("Submit"):
    if question.strip() == "":
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving answer..."):
            
            # Retrieve relevant chunks
            docs = retriever.invoke(question)
            context = "\n\n".join([doc.page_content for doc in docs])

            # Prompt template
            prompt = f"""
            Answer the question based only on the context below.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """

            response = llm.invoke(prompt)

            st.subheader("✅ Answer:")
            st.write(response)

            st.subheader("📚 Retrieved Chunks:")
            for i, doc in enumerate(docs, 1):
                st.markdown(f"**Chunk {i}:**")
                st.write(doc.page_content)
                st.write("------")