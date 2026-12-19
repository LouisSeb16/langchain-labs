import numpy as np
from dotenv import load_dotenv

load_dotenv()

# --- Part 1: the tiny worked example -------------------------------
q = np.array([1, 1])
docs = {
    "d1": np.array([3, 1]),
    "d2": np.array([1, 0]),
    "d3": np.array([-1, 0]),
    "d4": np.array([2, 2]),
}

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("name  dot   length  cosine")
for name, d in docs.items():
    print(f"{name}   {np.dot(q, d):>4}  {np.linalg.norm(d):.4f}  {cosine(q, d):.4f}")

# --- Part 2: are real embeddings already length 1? ------------------
from langchain_google_genai import GoogleGenerativeAIEmbeddings

emb = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
v1 = np.array(emb.embed_query("How many vacation days do I get?"))
v2 = np.array(emb.embed_query("What is the dress code?"))

print("\nlength of v1:", np.linalg.norm(v1))
print("length of v2:", np.linalg.norm(v2))
print("dot:", np.dot(v1, v2))
print("cosine:", cosine(v1, v2))