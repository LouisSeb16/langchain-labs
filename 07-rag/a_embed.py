import math

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)


sentences = [
    "Steps to reset your password",
    "How to change your email address",
    "Our office is closed on public holidays",
    "Recipe for jollof rice",
]

vectors = embeddings.embed_documents(sentences)
print(f"Each embedding has {len(vectors[0])} numbers.\n")

query = "I can't log in to my account"
query_vector = embeddings.embed_query(query)

print(f"Query: {query}\n")
for sentence, vector in zip(sentences, vectors):
    print(f"{cosine(query_vector, vector):.3f}  {sentence}")