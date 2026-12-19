# File: advanced_retrieval/hyde.py

from dotenv import load_dotenv

from langchain_classic.chains.hyde.base import HypotheticalDocumentEmbedder

from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma

import chromadb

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
# BASE EMBEDDINGS
# Used for:
# - document ingestion
# - normal vector embeddings
# ─────────────────────────────────────────────────────────────

base_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ─────────────────────────────────────────────────────────────
# HyDE PROMPT
# ─────────────────────────────────────────────────────────────

HYDE_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""
Write a detailed document passage that answers the question.

The passage should:
- sound like real documentation
- contain technical details
- include relevant terminology
- directly answer the query

Only return the document passage.

Question:
{question}

Passage:
"""
)

# ─────────────────────────────────────────────────────────────
# HyDE EMBEDDINGS
# Generates hypothetical answer first
# Then embeds generated text
# ─────────────────────────────────────────────────────────────

hyde_embeddings = HypotheticalDocumentEmbedder.from_llm(
    llm=llm,
    base_embeddings=base_embeddings,
    custom_prompt=HYDE_PROMPT
)

# ─────────────────────────────────────────────────────────────
# CHROMA DB
# IMPORTANT:
# Documents should already be stored using
# normal/base embeddings
# ─────────────────────────────────────────────────────────────

client = chromadb.PersistentClient(
    path="./chroma_db_rules"
)

vectorstore = Chroma(
    client=client,
    collection_name="langchain",
    embedding_function=hyde_embeddings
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
# QUERY
# ─────────────────────────────────────────────────────────────

question = "Dress Code"

docs = retriever.invoke(question)

# ─────────────────────────────────────────────────────────────
# OUTPUT
# ─────────────────────────────────────────────────────────────

print("\nHyDE Retrieval")
print("=" * 50)

for i, doc in enumerate(docs, start=1):
    print(f"\nDocument {i}")
    print("-" * 30)

    source = doc.metadata.get("source", "Unknown")
    print(f"Source: {source}\n")

    print(doc.page_content[:400])