import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv(".env", override=True)

api_key = os.getenv("PINECONE_API_KEY")
index_name = "rag-chatbox-384"

if not api_key:
    raise ValueError("Pinecone API key not found in .env")

pc = Pinecone(api_key=api_key)

if index_name not in pc.list_indexes().names():

    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print("Index created successfully!")

else:
    print("Index already exists!")

info = pc.describe_index(index_name)

print("Index name:", info.name)
print("Dimensions:", info.dimension)
print("Metric:", info.metric)
print("Status:", info.status)

if info.dimension != 384 or info.metric != "cosine":
    raise ValueError("Existing index is incompatible.")