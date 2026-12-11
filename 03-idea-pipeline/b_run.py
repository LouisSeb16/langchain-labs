from pipeline import build_pipeline

pipeline = build_pipeline()

topic = input("Topic: ").strip() or "lost umbrellas"

result = pipeline.invoke({"topic": topic})

print(f"TITLE: {result['title']}\n")
print(f"PITCH: {result['pitch']}\n")
print(f"AUDIENCE: {result['analysis']['audience']}\n")
print(f"RISKS: {result['analysis']['risks']}\n")