from a_loop import run_agent

question = "How many laptops are in stock? Keep trying until you get a number."
print("QUESTION:", question)
final, messages = run_agent(question)
print("\nFINAL ANSWER:", final)
print(f"({len(messages)} messages in state)")