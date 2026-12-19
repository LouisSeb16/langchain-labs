from a_loop import run_agent

QUESTIONS = [
    "What is the total cost of 2 webcams and 1 mouse?",  # 'webcam' is not in PRICES
    "What is the capital of France?",                    # needs no tool at all
]

for question in QUESTIONS:
    print("\n" + "=" * 60)
    print("QUESTION:", question)
    final, messages = run_agent(question)
    print("\nFINAL ANSWER:", final)
    print(f"({len(messages)} messages in state)")