from tone_chain import build_chain

chain = build_chain()

print("Tone translator. Press Enter on an empty text to quit.\n")

while True:
    text = input("Text: ").strip()
    if not text:
        break
    tone = input("Tone (e.g. formal, friendly, pirate): ").strip() or "neutral"

    print()
    
    try:
        for piece in chain.stream({"tone": tone, "text": text}):
            print(piece, end="", flush=True)
    except Exception as error:
        print(f"Error: {type(error).__name__}: {error}")
    print("\n")