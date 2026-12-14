from langchain_text_splitters import RecursiveCharacterTextSplitter

text = "\n\n".join(f"Paragraph {n}: " + "word " * 40 for n in range(1, 11))
print(f"Original text: {len(text)} characters\n")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=250)
chunks = splitter.create_documents([text])

print(f"{len(chunks)} chunks\n")
for number, chunk in enumerate(chunks, start=1):
    content = chunk.page_content
    print(f"Chunk {number}: {len(content)} characters")
    print(f"  starts: {content[:40]!r}")
    print(f"  ends:   {content[-40:]!r}")