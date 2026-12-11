from langchain.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agent import build_agent

agent = build_agent()
config: RunnableConfig = {"configurable": {"thread_id": "growth"}}

questions = [
    "Name a country in Africa.",
    "Name another one.",
    "And one more.",
    "Name a river in Europe.",
    "Another one.",
    "Name a mountain in Asia.",
    "Another one.",
    "Now list everything we have named so far.",
]

for number, question in enumerate(questions, start=1):
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    last = result["messages"][-1]
    usage = last.usage_metadata if isinstance(last, AIMessage) else None
    tokens = usage["input_tokens"] if usage else "n/a"
    print(f"Turn {number}: {len(result['messages'])} messages saved, input tokens sent: {tokens}")
    print(f"   Q: {question}")
    print(f"   A: {last.text}\n")