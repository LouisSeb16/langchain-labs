from langchain_core.runnables import RunnableConfig

from agent import build_agent

agent = build_agent()


def ask(question: str, thread_id: str) -> None:
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    print(f"[thread {thread_id}] {question}")
    print(f"  -> {result['messages'][-1].text}")
    print(f"  (messages in this thread: {len(result['messages'])})\n")


ask("Hi, my name is Louis.", "1")
ask("What is my name?", "1")
ask("What is my name?", "2")