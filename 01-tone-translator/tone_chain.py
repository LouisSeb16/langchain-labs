import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite text in the tone the user asks for. "
            "Keep the meaning. Reply with the rewritten text only.",
        ),
        ("human", "Tone: {tone}\n\nText: {text}"),
    ]
)


def build_chain():
    model = init_chat_model(
        os.environ["LLM_MODEL"],
        model_provider="google_genai",
        timeout=30,
        max_retries=1,
    )
    return PROMPT | model | StrOutputParser()