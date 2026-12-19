# Clinet -> ChromaDB (entry point)\
# memories -> ephemeral client memory (in-memory) or persistent client memory(disk-based)
# collection -> collection of documents, each document has an id, embedding, and metadata
# documet -> data representation or data point that we want to store in the collection, it can be a text, image, audio, video, etc. but we will focus on text data for now
# embedding -> vector representation of the document
# metadata -> additional information about the document, it can be anything that we want to store along with the document, it can be a timestamp, source, author, etc.
# ID -> unique identifier for each document in the collection, it can be a string or an integer, but we will use string for now

from sqlalchemy.orm import keyfunc_mapping
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

#embedding model -> numerical representation of the document, it can be a pre-trained model or a custom model, but we will use a pre-trained model for now
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs = {"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

#documet -> data representation or data point that we want to store in the collection, it can be a text, image, audio, video, etc. but we will focus on text data for now

data =[
    Document(
        page_content="the Refund policy allows the customors to return purchased products within 30 days",
        metadata={
            "source": "refund_policy.pdf", "page_number": 1,
            "department": "sales"
            }
    ),
    Document(
        page_content="the company provides 10 sick leaves per year for employees",
        metadata={
            "source": "hr_policy.pdf", "page_number": 1,
            "department": "human_resources"
            }
    ),
    Document(
        page_content="every developer must use python 3.13 version for development.",
        metadata={
            "source": "dev_policy.pdf", "page_number": 1,
            "department": "development"
            }
    ),


]
vector_store = Chroma.from_documents(
    documents=data,
    embedding=embedding_model,
    collection_name="company_policices"
)
#similarity search
# print("similarity search results:")
# results = vector_store.similarity_search("deadline for returning the product and refund policy", k=1)
# #print(results)
# for key, val in enumerate(results):
#    # print(f"similarity score: {key}")
#     print(key, val.page_content)
#     print(key, val.metadata)

# #metadata filtering
# print("metadata filtering results:")
# results = vector_store.similarity_search("do i get paid for sick leaves?", filter={"source": "hr_policy.pdf"},
# k=2
# )
# for key, val in enumerate(results):
#     print(key, val.page_content)
#     print(key, val.metadata)

new_docs = [
    Document(
        page_content = "interns recieve stipend of $1000 per month",
        metadata = {
            "source": "hr_policy.pdf", 
            "page_number": 2, 
            "department": "human_resources"}
    ),
    Document(
        page_content = "every Developer must use only chatGPT, Groq, Claude only, no other LLMs are allowed for development",
        metadata = {
            "source": "hr_policy.pdf", 
            "page_number": 2, 
            "department": "development"}
    )
]

vector_store.add_documents(documents=new_docs)

# results = vector_store.similarity_search("what is the stipend for interns?", filter={"source": "hr_policy.pdf"}, k=1)
# for key, val in enumerate(results):
#     print(key, val.page_content)
#     print(key, val.metadata)


# DELETION DEMO 
# # 1. Show all IDs before deletion
# print("\n--- IDs before deletion ---")
# print(vectorstore.get()["ids"])

# # 2. Delete using the manual ID
# print("\nDeleting 'refund_doc_1'...")
# vectorstore.delete(ids=["refund_doc_1"])

# # 3. Show all IDs after deletion
# print("\n--- IDs after deletion ---")
# print(vectorstore.get()["ids"])

# # 4. Search to verify (should find a DIFFERENT document now)
# print("\n--- Searching for refund policy after deletion ---")
# result = vectorstore.similarity_search("deadline for returning the product ?", k=1)

# for key, val in enumerate(result):
#     print(key, val.page_content)
#     print(key, val.metadata)

# Persistent database
# vectorstore_persistent = Chroma.from_documents(
#     documents=data,
#     embedding=embedding_model,
#     collection_name="company_policies_persistent",
#     persist_directory="./vector_store_persistent"
# )


# to get the documents
# print("\nQuerying Persistent DB before deletion")
# persistent_result = vectorstore_persistent.similarity_search("deadline for returning the product ?", k=1)

# for key, val in enumerate(persistent_result):
#     print(key, val.page_content)
#     print(key, val.metadata)

# # to delete the documents from persistent database

# # to see all documents
# print("\nIDs before deletion (Persistent)")
# print(vectorstore_persistent.get()["ids"])

# # to delete
# vectorstore_persistent.delete(ids=["refund_doc_1"])

# # to see all documents
# print("\nIDs after deletion (Persistent)")
# print(vectorstore_persistent.get()["ids"])

# Loading already existing Vector DB
load_vector_db  = Chroma(
    collection_name = "company_policies_persistent",
    embedding_function = embedding_model,
    persist_directory = "./vector_store_persistent" 
)


# # Access existing document
# print(" Accessing Existing Document")
# res = load_vector_db.get(
#     ids = ["refund_doc_1"]
# )
# print(res)

# Now Creating Retriver based on loaded Vector DB

retriver = load_vector_db.as_retriever(search_kwargs={"k": 1})

#testing retriever
res = retriver.invoke("deadline for returning the product and refund policy")
print(res)
# print(res[0].page_content)
# print(res[0].metadata)
