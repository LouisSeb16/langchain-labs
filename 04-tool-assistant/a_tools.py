from tools import calculate, current_time, list_notes, save_note

print("name:", calculate.name)
print("description:", calculate.description)
print("args:", calculate.args)
print()

print(calculate.invoke({"a": 6, "operator": "*", "b": 7}))
print(calculate.invoke({"a": 1, "operator": "/", "b": 0}))
print(current_time.invoke({"timezone": "Africa/Lagos"}))
print(current_time.invoke({"timezone": "Mars/Base"}))
print(save_note.invoke({"text": "buy milk"}))
print(list_notes.invoke({}))