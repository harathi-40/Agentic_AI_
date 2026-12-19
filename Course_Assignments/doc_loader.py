from langchain_core.documents import Document

# Creating document manually
data = [
    Document(
        page_content="the hotel is located in the city center and offers free wifi for the customers",
        metadata={
            "source": "hotel_services.pdf",
            "page_number": 5,
            "subject": "Hospitality"
        }
    ),
    Document(
        page_content="Students must carry their ID cards to enter the lab.",
        metadata={
            "source": "lab_rules.txt",
            "page": 2
        }
    )
]

# Loading or accessing the document
for doc in data:
    print(doc.page_content)   # document content
    print(doc.metadata)       # document metadata
    print()

