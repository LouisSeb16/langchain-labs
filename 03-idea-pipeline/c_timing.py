import time

from langchain_core.runnables import RunnableParallel

from pipeline import build_parts

parts = build_parts()
data = {"pitch": "PocketBrolly is an app that tracks your umbrella so you never lose it."}

start = time.perf_counter()
parts["audience"].invoke(data)
parts["risks"].invoke(data)
print(f"One after another: {time.perf_counter() - start:.1f}s")

both = RunnableParallel(audience=parts["audience"], risks=parts["risks"])

start = time.perf_counter()
both.invoke(data)
print(f"In parallel:       {time.perf_counter() - start:.1f}s")