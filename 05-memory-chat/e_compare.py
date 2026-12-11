import sys

from langchain.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agent import build_agent

mode = sys.argv[1] if len(sys.argv) > 1 else "plain"
agent = build_agent(summarize=(mode == "summary"))
config: RunnableConfig = {"configurable": {"thread_id": mode}}

questions = [
    "Describe Kenya in two sentences.",
    "Describe Nigeria in two sentences.",
    "Describe Egypt in two sentences.",
    "Describe the Danube river in two sentences.",
    "Describe the Rhine river in two sentences.",
    "Describe Mount Everest in two sentences.",
    "Describe K2 in two sentences.",
    "What was the very first place we discussed?",
]

total = 0
messages: list = []
final_answer = ""

for number, question in enumerate(questions, start=1):
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    messages = result["messages"]
    last = messages[-1]
    usage = last.usage_metadata if isinstance(last, AIMessage) else None
    tokens = usage["input_tokens"] if usage else 0
    total += tokens
    final_answer = last.text
    print(f"Turn {number}: {len(messages)} messages in state, input tokens: {tokens}")

print(f"\nMode: {mode}. Total input tokens: {total}")
print(f"Final answer: {final_answer}")

if messages:
    print(f"\nFirst saved message ({type(messages[0]).__name__}):")
    print(messages[0].text[:400])