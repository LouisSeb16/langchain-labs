import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

SYSTEM_PROMPT = "You are a friendly assistant. Keep answers short."


def build_agent(summarize: bool = False):
    model = init_chat_model(
        os.environ["LLM_MODEL"],
        model_provider="google_genai",
        timeout=30,
        max_retries=1,
    )
    middleware = []
    if summarize:
        middleware.append(
            SummarizationMiddleware(
                model=model,
                trigger=("messages", 8),
                keep=("messages", 4),
            )
        )
    return create_agent(
        model=model,
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )