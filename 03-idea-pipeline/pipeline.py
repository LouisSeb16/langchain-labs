import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()

TITLE_PROMPT = ChatPromptTemplate.from_template(
    "Invent one short, catchy name for an app about: {topic}. "
    "Reply with the name only."
)

PITCH_PROMPT = ChatPromptTemplate.from_template(
    "Write a one-sentence pitch for an app called {title} about: {topic}."
)

AUDIENCE_PROMPT = ChatPromptTemplate.from_template(
    "Describe the ideal first user for this app pitch, in two sentences:\n\n{pitch}"
)

RISKS_PROMPT = ChatPromptTemplate.from_template(
    "Name the two biggest risks for this app pitch, in two sentences:\n\n{pitch}"
)


def build_parts():
    model = init_chat_model(
        os.environ["LLM_MODEL"],
        model_provider="google_genai",
        timeout=30,
        max_retries=1,
    )
    parser = StrOutputParser()
    return {
        "title": TITLE_PROMPT | model | parser,
        "pitch": PITCH_PROMPT | model | parser,
        "audience": AUDIENCE_PROMPT | model | parser,
        "risks": RISKS_PROMPT | model | parser,
    }


def build_pipeline():
    parts = build_parts()
    analysis = RunnableParallel(audience=parts["audience"], risks=parts["risks"])
    return (
        RunnablePassthrough.assign(title=parts["title"])
        | RunnablePassthrough.assign(pitch=parts["pitch"])
        | RunnablePassthrough.assign(analysis=analysis)
    )