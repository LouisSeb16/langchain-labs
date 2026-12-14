import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from summarizer import MAP_PROMPT

load_dotenv()

model = init_chat_model(
    os.environ["LLM_MODEL"],
    model_provider="google_genai",
    timeout=30,
    max_retries=1,
)

text = (Path(__file__).parent / "sample.md").read_text(encoding="utf-8")[2800:4300]
messages = (MAP_PROMPT | model).batch([{"text": text}] * 6, config={"max_concurrency": 3})

for number, message in enumerate(messages, start=1):
    blocks = message.content if isinstance(message.content, list) else [message.content]
    flagged = re.findall(r"[,.;:][A-Za-z]|wrotedown", message.text)
    print(f"Sample {number}: {len(blocks)} block(s), suspicious: {flagged or 'none'}")