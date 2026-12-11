from langchain.messages import AIMessage, ToolMessage

from agent import build_agent

agent = build_agent()

question = "What is 1234 times 5678? Also, what time is it in London?"
result = agent.invoke({"messages": [{"role": "user", "content": question}]})

for message in result["messages"]:
    if isinstance(message, AIMessage) and message.tool_calls:
        for call in message.tool_calls:
            print(f"AI wants a tool -> {call['name']} {call['args']}")
    elif isinstance(message, ToolMessage):
        print(f"Tool result ({message.name}) -> {message.content}")
    else:
        print(f"{type(message).__name__}: {message.text}")
    print()