from pathlib import Path

from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from loaders import load_document

load_dotenv()

documents = load_document(str(Path(__file__).parent / "handbook.md"))
splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=0)
chunks = splitter.split_documents(documents)
print(f"{len(chunks)} chunks\n")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
store = InMemoryVectorStore(embeddings)
store.add_documents(chunks)

questions = [
    "How many vacation days do new employees get?",
    "What is the most I can spend without finance approval?",
    "Can I work from another country?",
    "How fast must I report a security problem?",
    "What is the dress code?",
]

for question in questions:
    print(f"Q: {question}")
    for document, score in store.similarity_search_with_score(question, k=2):
        preview = document.page_content[:70].replace("\n", " ")  # pyright: ignore[reportGeneralTypeIssues]
        print(f"  {score:.3f}  {preview}...")
    print()