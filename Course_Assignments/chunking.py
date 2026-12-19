from langchain_text_splitters import RecursiveCharacterTextSplitter

# Sample text
text = """
The hotel provides free breakfast and room service for all guests.
Guests can check in after 12 PM.
Swimming pool and gym facilities are available.
"""

# Create splitter object
splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10
)

# Split text into chunks
chunks = splitter.split_text(text)

# Print chunks
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(chunk)
    print()