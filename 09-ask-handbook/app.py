import gradio as gr

from rag_core import THRESHOLD, Source, answer, build_db, retrieve

db = build_db()  # embeds once, then loads from the cache file


def explain(error: Exception) -> str:
    text = str(error)
    if "RESOURCE_EXHAUSTED" in text or "429" in text:
        return "Rate limit reached (429). Wait a minute and try again."
    if "503" in text or "UNAVAILABLE" in text:
        return "The model is overloaded right now (503). Try again in a moment."
    return f"Something went wrong ({type(error).__name__})."


def format_sources(sources: list[Source]) -> str:
    if not sources:
        return "_No chunks passed the filter._"
    parts = []
    for n, s in enumerate(sources, start=1):
        parts.append(f"**[{n}] {s.title}** (similarity {s.score:.3f})\n\n> {s.text}")
    return "\n\n".join(parts)


def ask(question: str, rerank: bool, threshold: float):
    if not question.strip():
        yield "Type a question first.", ""
        return
    yield "Searching the handbook...", ""
    try:
        sources = retrieve(db, question, rerank=rerank, threshold=threshold)
        yield "Writing the answer...", format_sources(sources)
        yield answer(question, sources), format_sources(sources)
    except Exception as error:
        yield explain(error), ""


with gr.Blocks(title="Ask the handbook") as demo:
    gr.Markdown("# Ask the handbook\nAnswers come only from the 36 handbook chunks.")
    question = gr.Textbox(
        label="Your question",
        placeholder="e.g. How many days a week can I work from home?",
    )
    with gr.Row():
        rerank = gr.Checkbox(
            label="Re-rank with the LLM (one extra call, cleaner sources)", value=False
        )
        threshold = gr.Slider(
            minimum=0.60, maximum=0.80, step=0.01, value=THRESHOLD,
            label="Similarity threshold (used when re-rank is off)",
        )
    ask_btn = gr.Button("Ask", variant="primary")
    gr.Markdown("### Answer")
    answer_box = gr.Markdown()
    gr.Markdown("### Sources")
    sources_box = gr.Markdown()

    inputs = [question, rerank, threshold]
    outputs = [answer_box, sources_box]
    ask_btn.click(ask, inputs, outputs)
    question.submit(ask, inputs, outputs)

if __name__ == "__main__":
    demo.launch()