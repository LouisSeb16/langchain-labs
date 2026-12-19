import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages import BaseMessage
import json
from collections import Counter

from tools import TOOLS

load_dotenv()

model = init_chat_model(os.environ["LLM_MODEL"], model_provider="google_genai")
model_with_tools = model.bind_tools(TOOLS)
tools_by_name = {t.name: t for t in TOOLS}

SYSTEM = (
    "You are a purchasing assistant. Use the tools to look up prices and to do "
    "arithmetic. Never guess a price or do arithmetic in your head."
)
MAX_STEPS = 6  # our own limit, instead of the framework's 9,999
MAX_REPEATS = 2  # the same tool call with the same arguments may run at most twice 


def run_agent(question: str) -> tuple[str, list[BaseMessage]]:
    seen: Counter[str] = Counter()
    messages: list[BaseMessage] = [SystemMessage(SYSTEM), HumanMessage(question)]
    for step in range(1, MAX_STEPS + 1):
        ai = model_with_tools.invoke(messages)
        messages.append(ai)
        print(f"\nSTEP {step}: model replied")
        if not ai.tool_calls:
            print("  no tool calls -> this is the final answer")
            return ai.text, messages
        for call in ai.tool_calls:
            print(f"  tool call: {call['name']}({call['args']})")
            key = f"{call['name']}:{json.dumps(call['args'], sort_keys=True)}"
            seen[key] += 1
            if seen[key] > MAX_REPEATS:
                result = ToolMessage(
                    content=(
                        "Blocked: you already made this exact call twice. Do not repeat it. "
                        "Give the user your best answer with what you have, and say what failed."
                    ),
                    tool_call_id=call["id"],
                )
                print("  BLOCKED: repeated call")
            else:
                try:
                    result = tools_by_name[call["name"]].invoke(call)
                except Exception as error:
                    result = ToolMessage(content=f"Error: {error}", tool_call_id=call["id"])
            print(f"  result: {result.content}")
            messages.append(result)
    return f"Stopped after {MAX_STEPS} steps without a final answer.", messages


if __name__ == "__main__":
    question = "What is the total cost of 3 laptops and 2 monitors, plus 10% tax?"
    print("QUESTION:", question)
    final, messages = run_agent(question)
    print("\nFINAL ANSWER:", final)

    print("\nThe whole state of the agent is this list of messages:")
    for m in messages:
        print(" ", type(m).__name__)