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

inputs = {"tone": "formal", "text": "hey, can u send me the report asap? thx"}

print(prompt.invoke(inputs))
print("---")

chain = prompt | model | StrOutputParser()
print(chain.invoke(inputs))