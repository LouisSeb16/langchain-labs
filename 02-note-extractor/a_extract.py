import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from schema import MeetingNote

load_dotenv()

model = init_chat_model(
    os.environ["LLM_MODEL"],
    model_provider="google_genai",
    timeout=30,
    max_retries=1,
)
structured_model = model.with_structured_output(MeetingNote)

NOTE = """
standup w/ sam and priya mon. api rate limits still breaking checkout,
decided to cache the product list for 5 min. sam to fix the retry bug by friday.
priya will write the tests. maybe move launch to jan?? not decided.
need someone to ping design about the banner
"""

result = structured_model.invoke(NOTE)

if not isinstance(result, MeetingNote):
    raise TypeError(f"Expected a MeetingNote, got {type(result).__name__}: {result}")

print(type(result).__name__)
print(result.model_dump_json(indent=2))