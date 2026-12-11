import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from tools import calculate, current_time, list_notes, save_note

load_dotenv()

SYSTEM_PROMPT = (
    "You are a helpful assistant with a calculator, a clock and a notepad. "
    "Use a tool whenever it helps. Never do arithmetic in your head; "
    "always use the calculator."
)


def build_agent():
    model = init_chat_model(
        os.environ["LLM_MODEL"],
        model_provider="google_genai",
        timeout=30,
        max_retries=1,
    )
    return create_agent(
        model=model,
        tools=[calculate, current_time, save_note, list_notes],
        system_prompt=SYSTEM_PROMPT,
    )