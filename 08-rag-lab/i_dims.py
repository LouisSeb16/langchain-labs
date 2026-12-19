from b_vectordb import VectorDB, load_chunks
from d_metrics import evaluate
from g_dataset2 import EVAL_SET2, EVAL_HARD

chunks = load_chunks("handbook2.md")
db = VectorDB()
db.add(chunks)
EVAL_ALL = EVAL_SET2 + EVAL_HARD
NO_LIMIT = float("-inf")  # keep every score, even negative ones

print(" dims  normalized | top-1 acc  recall@3  MRR@3")
for dims in [3072, 768, 256, 64, 32, 16, 8]:
    for normalize in (True, False):
        db.dims = dims
        db.normalize = normalize
        p1, _, _, _ = evaluate(db, chunks, 1, NO_LIMIT, eval_set=EVAL_ALL)
        _, r3, _, mrr3 = evaluate(db, chunks, 3, NO_LIMIT, eval_set=EVAL_ALL)
        print(f" {dims:>4}  {str(normalize):<10} |   {p1:.2f}      {r3:.2f}     {mrr3:.2f}")