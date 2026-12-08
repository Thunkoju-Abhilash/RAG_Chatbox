
import os
import io
import json
import hashlib
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from database import (
    initialize_database,
    save_message,
    load_messages,
    clear_messages
)


# -------------------------------
# 1. INITIAL CONFIGURATION
# -------------------------------

load_dotenv()

st.set_page_config(
    page_title="RAG AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG-Based AI Chatbot")
st.write("Upload your PDF documents and ask questions.")

BASE_DIR = Path(__file__).resolve().parent

VECTOR_DIR = BASE_DIR / "vectorstore"
INFO_FILE = VECTOR_DIR / "index_info.json"

VECTOR_DIR.mkdir(exist_ok=True)

api_key = os.getenv("GROQ_API_KEY")


# -------------------------------
# 2. INITIALIZE DATABASE
# -------------------------------

initialize_database()


# -------------------------------
# 3. LOAD EMBEDDING MODEL
# -------------------------------

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -------------------------------
# 4. SESSION STATE
# -------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "index_signature" not in st.session_state:
    st.session_state.index_signature = None


# Restore previous conversation and sources
def restore_chat_messages():

    restored = load_messages()

    for message in restored:

        if message["role"] == "assistant":

            try:

                saved_data = json.loads(message["content"])

                if isinstance(saved_data, dict) and "answer" in saved_data:

                    message["content"] = saved_data["answer"]

                    message["sources"] = saved_data.get(
                        "sources", []
                    )

            except (json.JSONDecodeError, TypeError):

                # Support older messages saved as plain text
                pass

    return restored


if "messages" not in st.session_state:

    st.session_state.messages = restore_chat_messages()


# -------------------------------
# 5. DOCUMENT UPLOAD
# -------------------------------

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# -------------------------------
# 6. GENERATE DOCUMENT SIGNATURE
# -------------------------------

def generate_signature(files):

    hasher = hashlib.sha256()

    for name, content in sorted(files):

        hasher.update(name.encode("utf-8"))
        hasher.update(content)

    return hasher.hexdigest()


# -------------------------------
# 7. EXTRACT PDF TEXT
# -------------------------------

def extract_documents(files):

    documents = []

    for filename, content in files:

        reader = PdfReader(io.BytesIO(content))

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_number + 1
                        }
                    )
                )

    return documents


# -------------------------------
# 8. LOAD OR CREATE VECTORSTORE
# -------------------------------

def load_or_create_vectorstore(files):

    signature = generate_signature(files)

    embeddings = load_embeddings()

    if (
        INFO_FILE.exists()
        and (VECTOR_DIR / "index.faiss").exists()
        and (VECTOR_DIR / "index.pkl").exists()
    ):

        try:

            info = json.loads(INFO_FILE.read_text())

            if info.get("signature") == signature:

                return (
                    FAISS.load_local(
                        str(VECTOR_DIR),
                        embeddings,
                        allow_dangerous_deserialization=True
                    ),
                    signature,
                    False
                )

        except Exception:
            pass

    documents = extract_documents(files)

    if not documents:

        raise ValueError(
            "No readable text found in the uploaded PDFs."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(str(VECTOR_DIR))

    INFO_FILE.write_text(
        json.dumps({"signature": signature}, indent=4)
    )

    return vectorstore, signature, True


# -------------------------------
# 9. PROCESS UPLOADED DOCUMENTS
# -------------------------------

if uploaded_files:

    file_data = [
        (file.name, file.getvalue())
        for file in uploaded_files
    ]

    signature = generate_signature(file_data)

    if st.session_state.index_signature != signature:

        with st.spinner("Processing your PDF documents..."):

            try:

                vectorstore, signature, created = (
                    load_or_create_vectorstore(file_data)
                )

                st.session_state.vectorstore = vectorstore

                st.session_state.index_signature = signature

                # Clear old conversation for different documents
                st.session_state.messages = []

                clear_messages()

                if created:

                    st.success(
                        "New document index created and saved!"
                    )

                else:

                    st.success(
                        "Loaded your previously saved document index!"
                    )

            except Exception as error:

                st.error(
                    f"Document processing failed: {error}"
                )

                st.stop()


else:

    # Load previously saved FAISS index

    if (
        st.session_state.vectorstore is None
        and (VECTOR_DIR / "index.faiss").exists()
        and (VECTOR_DIR / "index.pkl").exists()
    ):

        try:

            st.session_state.vectorstore = FAISS.load_local(
                str(VECTOR_DIR),
                load_embeddings(),
                allow_dangerous_deserialization=True
            )

            st.success(
                "Loaded your previously saved documents."
            )

        except Exception as error:

            st.error(
                f"Could not load saved index: {error}"
            )


# -------------------------------
# 10. CHAT INTERFACE
# -------------------------------

if st.session_state.vectorstore is not None:

    st.divider()

    st.subheader("💬 Chat with your documents")

    # Clear conversation

    if st.button("Clear Chat History"):

        clear_messages()

        st.session_state.messages = []

        st.rerun()

    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("View Sources"):

                    for source in message["sources"]:

                        st.write(source)

    # New question input

    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        if not api_key:

            st.error(
                "GROQ_API_KEY is missing from your .env file."
            )

            st.stop()

        # Save user question

        user_message = {
            "role": "user",
            "content": question
        }

        st.session_state.messages.append(user_message)

        save_message("user", question)

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching documents..."):

                try:

                    # Retrieve relevant document chunks

                    relevant_docs = (
                        st.session_state.vectorstore.similarity_search(
                            question,
                            k=4
                        )
                    )

                    context = "\n\n".join(
                        doc.page_content
                        for doc in relevant_docs
                    )

                    # Chat prompt with conversation memory

                    prompt_template = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            """You are an intelligent document assistant.

                            Answer questions using the provided document context.

                            Use the previous conversation to understand
                            follow-up questions and references such as
                            "it", "they", and "this".

                            Use only the document context for factual answers.

                            If the answer is not present in the document
                            context, clearly say so.

                            Previous conversation:
                            {chat_history}

                            Document context:
                            {context}"""
                        ),
                        ("human", "{question}")
                    ])

                    # Initialize Groq LLM

                    llm = ChatGroq(
                        model="openai/gpt-oss-20b",
                        temperature=0,
                        api_key=api_key
                    )

                    chain = prompt_template | llm

                    # Get previous conversation
                    # Exclude the current question

                    previous_messages = (
                        st.session_state.messages[:-1]
                    )

                    # Use the latest 10 messages

                    chat_history = "\n".join(
                        f"{message['role']}: {message['content']}"
                        for message in previous_messages[-10:]
                    )

                    # Generate answer using context and history

                    response = chain.invoke({
                        "context": context,
                        "question": question,
                        "chat_history": chat_history
                    })

                    answer = response.content

                    st.markdown(answer)

                    # Collect PDF sources

                    sources = [
                        f"{doc.metadata['source']} - "
                        f"Page {doc.metadata['page']}"
                        for doc in relevant_docs
                    ]

                    with st.expander("View Sources"):

                        for source in sources:

                            st.write(source)

                    # Save assistant answer

                    assistant_message = {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }

                    st.session_state.messages.append(
                        assistant_message
                    )

                    # Save answer and sources in SQLite

                    save_message(
                        "assistant",
                        json.dumps({
                            "answer": answer,
                            "sources": sources
                        })
                    )

                except Exception as error:

                    st.error(
                        f"AI response failed: {error}"
                    )

                    # Remove failed question from memory

                    st.session_state.messages.pop()

                    # Restore database without failed question

                    clear_messages()

                    for message in st.session_state.messages:

                        if message["role"] == "user":

                            save_message(
                                "user",
                                message["content"]
                            )

                        else:

                            save_message(
                                "assistant",
                                json.dumps({
                                    "answer": message["content"],
                                    "sources": message.get(
                                        "sources", []
                                    )
                                })
                            )

else:

    st.info(
        "Upload a PDF or add documents to create your document index."
    )
