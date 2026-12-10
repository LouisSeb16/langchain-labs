import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    os.environ["LLM_MODEL"],
    model_provider="google_genai",
    timeout=30,
    max_retries=1,
)

response = model.invoke("Explain what an API is in one sentence.")

print(type(response).__name__)
print(response.content)