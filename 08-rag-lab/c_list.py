from b_vectordb import load_chunks

for i, chunk in enumerate(load_chunks("handbook.md")):
    print(i, chunk)
    print()