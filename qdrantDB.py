# Part 1 - Imports and environments

import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from groq import Groq

# load variabls from .env
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Part - 2 connect to qdrant
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout = 60
)

print("Connected to Qdrant cloud!")

# part 3 - Create qdrant collection

COLLECTION_NAME = "knowledge"
EMBEDDING_SIZE = 384

# delete collection if it is exist
if client.collection_exists(COLLECTION_NAME):
    print( f"Deleting existing collection: {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)


# create collection
client.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        distance = Distance.COSINE,
    ),
)

print(f"Created collection: {COLLECTION_NAME}")
print(f"Vector size: {EMBEDDING_SIZE}")
print("Distance: COSINE")



# part - 4 Load knowledge.txt

with open("knowledge.txt", "r", encoding="utf-8") as f:
    documents = [
        line.strip()
        for line in f
        if line.strip()
    ]

# it will store as
# ["line 1", "line 2", "line 3", ---]

print(f"Loaded {len(documents)} documents")



# part 5 - create embeddings

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")  #384

print("Embedding model ready!")


embeddings = model.encode(documents)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size : {len(embeddings[0])}")


# part - 6 - create QDRANT POINTS

points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id = i+1,  # id = 1
        
        vector = embedding.tolist(),

        payload  = {
            "text" : documents[i]
        }
    )

    points.append(point)


# part  7 -Upload to QDRANT

client.upsert( #insert + upload
    collection_name = COLLECTION_NAME,
    points = points
)


print(f"Uploaded {len(points)} documents to QDRANT!")



# search QDRANT

def search(query, top_k = 3):

    # convert the question into an embedding
    query_vector = model.encode(query).tolist()

    # Search Qdrant for similar vectors
    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True,
    )

    return results.points


# part - 9 -- TEST SEARCH

query = "how many vacation days do I get?"

results = search(query, top_k=3)

print("\n Search Results: ")

for result in results:
    print(f"Score: {result.score:.3f}")
    print(result.payload["text"])
    print()



# PART - 10 - Connect to groq

groq_client = Groq(
    api_key = GROQ_API_KEY
)

# part - 11 --- ask llm


def ask_llm(question, context):

    prompt = f"""
    Answer the question using only the information provided below.

    Context:
    {context}

    Question:
    {question}

    If the answer is not present in the context, say:
    "I don't know based on the provided information."
    """

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content



# part - 12 - complete RAG Pipeline

question = "how many vacation days do I get?"

results = search(question, top_k=3)

# Extract text from the search results
context = "\n".join(
    result.payload["text"]
    for result in results
)

answer = ask_llm(question, context)

print("\n Final Answer")
print(answer)


