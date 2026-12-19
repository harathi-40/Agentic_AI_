import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# Documents
data = [
    Document(
        page_content="The refund policy allows customers to return purchased products within 30 days.",
        metadata={
            "source": "refund_policy.pdf",
            "page_number": 1,
            "department": "sales"
        }
    ),

    Document(
        page_content="The company provides 10 sick leaves per year for employees.",
        metadata={
            "source": "hr_policy.pdf",
            "page_number": 1,
            "department": "human_resources"
        }
    ),

    Document(
        page_content="Every developer must use Python 3.13 version for development.",
        metadata={
            "source": "dev_policy.pdf",
            "page_number": 1,
            "department": "development"
        }
    ),
]

# Create vector store
vector_store = Chroma.from_documents(
    documents=data,
    embedding=embedding_model,
    collection_name="company_policies"
)

# -------------------------
# Similarity Search
# -------------------------

print("\nSimilarity Search Results:\n")

results = vector_store.similarity_search(
    "refund policy for returning products",
    k=1
)

for i, doc in enumerate(results):
    print(f"Result {i+1}")
    print(doc.page_content)
    print(doc.metadata)
    print()


# -------------------------
# Metadata Filtering
# -------------------------

print("\nMetadata Filtering Results:\n")

results = vector_store.similarity_search(
    query="sick leaves for employees",
    k=2,
    where={"source": "hr_policy.pdf"}
)

for i, doc in enumerate(results):
    print(f"Result {i+1}")
    print(doc.page_content)
    print(doc.metadata)
    print()