from langchain.messages import AIMessage

from agent import build_agent

agent = build_agent()

print("Tool assistant. Press Enter on an empty line to quit.\n")

while True:
    question = input("You: ").strip()
    if not question:
        break

    try:
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    except Exception as error:
        print(f"Error: {type(error).__name__}: {error}\n")
        continue

    messages = result["messages"]
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                print(f"  [tool] {call['name']} {call['args']}")
    print(f"Assistant: {messages[-1].text}\n")