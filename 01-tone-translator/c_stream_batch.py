import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

model = init_chat_model(
    os.environ["LLM_MODEL"],
    model_provider="google_genai",
    timeout=30,
    max_retries=1,
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite text in the tone the user asks for. "
            "Keep the meaning. Reply with the rewritten text only.",
        ),
        ("human", "Tone: {tone}\n\nText: {text}"),
    ]
)

chain = prompt | model | StrOutputParser()

text = "hey, can u send me the report asap? thx"

print("STREAM:")
for piece in chain.stream({"tone": "friendly", "text": text}):
    print(piece, end="", flush=True)
print("\n")

print("BATCH:")
tones = ["formal", "friendly", "pirate"]
results = chain.batch([{"tone": tone, "text": text} for tone in tones])
for tone, result in zip(tones, results):
    print(f"{tone}: {result}")