import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

from schema import MeetingNote

load_dotenv()

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract structured information from rough meeting notes. "
            "Use only what is written in the notes. If an owner or a due date "
            "is not stated, leave it empty. Do not turn ideas that were not "
            "decided into decisions; put them in open_questions instead.",
        ),
        ("human", "{note}"),
    ]
)


def build_extractor():
    model = init_chat_model(
        os.environ["LLM_MODEL"],
        model_provider="google_genai",
        timeout=30,
        max_retries=1,
    )
    structured_model = model.with_structured_output(MeetingNote)
    return PROMPT | structured_model