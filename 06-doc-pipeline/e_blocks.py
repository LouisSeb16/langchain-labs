import os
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
messages = (MAP_PROMPT | model).batch([{"text": text}] * 8, config={"max_concurrency": 3})

multi = 0
for number, message in enumerate(messages, start=1):
    content = message.content
    if not isinstance(content, list) or len(content) < 2:
        continue
    multi += 1
    print(f"Sample {number}: {len(content)} blocks")
    first_text = ""
    for index, block in enumerate(content, start=1):
        block_text = block.get("text", "") if isinstance(block, dict) else str(block)
        if index == 1:
            first_text = block_text
        print(f"  block {index}: starts {block_text[:30]!r}, ends {block_text[-30:]!r}")
    join_at = len(first_text)
    print(f"  message.text around the join: {message.text[max(0, join_at - 20):join_at + 20]!r}\n")

print(f"{multi} of {len(messages)} replies had more than one block.")