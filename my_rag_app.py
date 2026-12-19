# ============================================================
# Research Paper Explainer - RAG Assistant
# ============================================================

# PDF -> Loader -> Chunking -> Embedding -> VectorStore
# -> Retriever -> Memory -> Prompt -> LLM -> Output

# ============================================================
# IMPORTS
# ============================================================
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel
)

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_classic.memory import ConversationBufferWindowMemory

from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()

# ============================================================
# LOAD PDF
# ============================================================

# Change your PDF path here
loader = PyPDFLoader("data\\Research paper2.pdf")
#loader = PyPDFLoader("data\\annual-report.pdf")

pages = loader.load()

print(f"\nLoaded {len(pages)} pages successfully.\n")


# ============================================================
# CHECK WHETHER DOCUMENT IS A RESEARCH PAPER
# ============================================================

def is_research_paper(pages):

    combined_text = " ".join(
        page.page_content[:2000]
        for page in pages[:3]
    ).lower()

    research_keywords = [
        "abstract",
        "keywords",
        "introduction",
        "objectives",
        "scope",
        "methodology",
        "results",
        "conclusion",
        "acknowledgement",
        "references",
    ]

    match_count = sum(
        keyword in combined_text
        for keyword in research_keywords
    )

    return match_count >= 4


# Validate document

if not is_research_paper(pages):

    print("\n❌ This document is NOT a research paper.")
    print("Please provide a research paper PDF.\n")

    exit()


print("✅ Research paper detected successfully.\n")


# ============================================================
# CHUNKING
# ============================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(pages)

print(f"Total Chunks Created : {len(chunks)}")


# ============================================================
# EMBEDDING MODEL
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# VECTOR STORE (CHROMA DB)
# ============================================================

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="data/vector_store"
)


# ============================================================
# ADD SIMPLE MANUAL DOCUMENT
# ============================================================

# docs_simple = [
#     Document(
#         page_content="""
#         Graph Metric Aware Energy Optimization
#         for Internet of Things Wireless Sensor Networks
#         """,
#         metadata={
#             "title": "Research Paper",
#             "source": "manual"
#         }
#     )
# ]

# vector_store.add_documents(docs_simple)

# print("\n Vector Store Updated Successfully!!!\n")


# ============================================================
# RETRIEVER
# ============================================================

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


# ============================================================
# LLM
# ============================================================

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0.5
)

# ============================================================
# MEMORY
# ============================================================

memory = ConversationBufferWindowMemory(
    k=5,
    return_messages=True
)


# ============================================================
# PROMPT TEMPLATE
# ============================================================

prompt = ChatPromptTemplate.from_messages([

    ("system",
     """
You are a helpful Research Paper Explainer Assistant.

Your job is to help students understand research papers.

IMPORTANT RULES:

1. Answer ONLY from the provided research paper context.

2. Use previous chat history when needed.

3. If the answer is NOT available in the paper,
say:
"I don't have enough information in the research paper."

4. If the uploaded document is NOT a research paper,
say:
"This document is not a research paper.
Please provide a research paper PDF."

5. Explain concepts clearly and simply.
6. ELI5 (Explain Like I'm 5) when possible.

--------------------------------------------------

Chat History:
{chat_history}

--------------------------------------------------

Research Paper Context:
{context}

--------------------------------------------------
"""),

    ("human", "{question}")

])


# ============================================================
# FORMAT RETRIEVED DOCUMENTS
# ============================================================

def format_docs(docs):

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


# ============================================================
# RAG CHAIN
# ============================================================

rag_chain = (

    RunnableParallel(

        context=retriever | format_docs,

        question=RunnablePassthrough(),

        chat_history=lambda x:
        memory.load_memory_variables({})["history"]

    )

    | prompt
    | llm
    | StrOutputParser()

)


# ============================================================
# CHAT LOOP
# ============================================================

print("====================================================")
print(" Research Paper Assistant Started!")
print("Type 'quit' to exit.")
print("====================================================\n")


while True:

    question = input("Ask a Question : ")

    # Exit condition
    if question.lower() == "quit":

        print("\n Exiting Research Assistant...\n")
        break


    # Generate response
    response = rag_chain.invoke(question)


    # Save conversation to memory
    memory.save_context(
        {"input": question},
        {"output": response}
    )


    # Print response
    print("\nAI Response:\n")

    print(response)

    print("\n" + "=" * 60 + "\n")