from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough


def make_title(data: dict) -> str:
    return data["topic"].title()


def make_pitch(data: dict) -> str:
    return f"{data['title']}: an app for {data['topic']}"


chain = RunnablePassthrough.assign(
    title=RunnableLambda(make_title)
) | RunnablePassthrough.assign(pitch=RunnableLambda(make_pitch))

print(chain.invoke({"topic": "lost umbrellas"}))
print()

def shout(data: dict) -> str:
    return data["topic"].upper()


def length(data: dict) -> int:
    return len(data["topic"])


side_by_side = RunnableParallel(
    shout=RunnableLambda(shout),
    length=RunnableLambda(length),
)

print(side_by_side.invoke({"topic": "lost umbrellas"}))