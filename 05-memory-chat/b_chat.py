from langchain_core.runnables import RunnableConfig

from agent import build_agent

agent = build_agent()
thread_id = "default"

print("Memory chat. Commands: /thread NAME switches conversation, empty line quits.\n")

while True:
    text = input(f"[{thread_id}] You: ").strip()
    if not text:
        break

    if text.startswith("/thread "):
        thread_id = text.removeprefix("/thread ").strip() or "default"
        print(f"Switched to thread '{thread_id}'.\n")
        continue

    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": text}]}, config
        )
    except Exception as error:
        print(f"Error: {type(error).__name__}: {error}\n")
        continue

    print(f"Assistant: {result['messages'][-1].text}\n")