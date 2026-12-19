# File: conversational_rag_lcel.py

from dotenv import load_dotenv

import chromadb

from operator import itemgetter

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)

from langchain_community.chat_message_histories import (
    ChatMessageHistory
)

# ─────────────────────────────────────────────────────────────
# LOAD ENV
# ─────────────────────────────────────────────────────────────

load_dotenv()

# ─────────────────────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────────────────────

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# ─────────────────────────────────────────────────────────────
# EMBEDDINGS
# ─────────────────────────────────────────────────────────────

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ─────────────────────────────────────────────────────────────
# VECTOR DB
# ─────────────────────────────────────────────────────────────

client = chromadb.PersistentClient(
    path="./chroma_db_rules"
)

vectorstore = Chroma(
    client=client,
    collection_name="langchain",
    embedding_function=embeddings
)

# ─────────────────────────────────────────────────────────────
# RETRIEVER
# ─────────────────────────────────────────────────────────────

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 20,
        "lambda_mult": 0.5
    }
)

# ─────────────────────────────────────────────────────────────
# FORMAT DOCUMENTS
# ─────────────────────────────────────────────────────────────

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ─────────────────────────────────────────────────────────────
# QUESTION REWRITING PROMPT
# ─────────────────────────────────────────────────────────────

rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
Rewrite the user's question into a standalone question
using the conversation history.

Only rewrite if necessary.
"""
    ),

    MessagesPlaceholder("chat_history"),

    ("human", "{input}")
])

# ─────────────────────────────────────────────────────────────
# QUESTION REWRITING CHAIN
# ─────────────────────────────────────────────────────────────

rewrite_chain = (
    rewrite_prompt
    | llm
    | StrOutputParser()
)

# ─────────────────────────────────────────────────────────────
# QA PROMPT
# ─────────────────────────────────────────────────────────────

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an enterprise AI assistant.

Answer ONLY from the provided context.

If the answer is unavailable, say:

"I don't have enough information from the documents."

Context:
{context}
"""
    ),

    MessagesPlaceholder("chat_history"),

    ("human", "{input}")
])

# ─────────────────────────────────────────────────────────────
# RETRIEVAL CHAIN
# ─────────────────────────────────────────────────────────────

retrieval_chain = (
    RunnablePassthrough.assign(
        standalone_question=rewrite_chain
    )

    | RunnablePassthrough.assign(
        context=(
            itemgetter("standalone_question")
            | retriever
            | RunnableLambda(format_docs)
        )
    )
)

# ─────────────────────────────────────────────────────────────
# FULL RAG PIPELINE
# ─────────────────────────────────────────────────────────────

rag_chain = (
    retrieval_chain
    | qa_prompt
    | llm
    | StrOutputParser()
)

# ─────────────────────────────────────────────────────────────
# MEMORY STORE
# ─────────────────────────────────────────────────────────────

store = {}

def get_session_history(session_id):

    if session_id not in store:
        store[session_id] = ChatMessageHistory()

    return store[session_id]

# ─────────────────────────────────────────────────────────────
# CONVERSATIONAL RAG
# ─────────────────────────────────────────────────────────────

chatbot = RunnableWithMessageHistory(

    rag_chain,

    get_session_history,

    input_messages_key="input",

    history_messages_key="chat_history"
)

# ─────────────────────────────────────────────────────────────
# CHAT LOOP
# ─────────────────────────────────────────────────────────────

while True:

    question = input("\nAsk: ")

    if question.lower() == "exit":
        break

    response = chatbot.invoke(

        {"input": question},

        config={
            "configurable": {
                "session_id": "user_001"
            }
        }
    )

    print("\nAnswer")
    print("=" * 50)

    print(response)