from b_vectordb import VectorDB, load_chunks
from c_dataset import EVAL_SET


def evaluate(db, chunks, k, threshold, verbose=False, eval_set=EVAL_SET, search_fn=None):
    precisions, recalls, rrs = [], [], []

    for item in eval_set:
        if search_fn:
            got = search_fn(item["question"])  # list of chunk numbers, best first
        else:
            hits = db.search(item["question"], k=k, threshold=threshold)
            got = [chunks.index(text) for _, text in hits]  # chunk numbers, best first
        correct = set(item["correct"])

        found = [i for i in got if i in correct]  # correct chunks we retrieved
        precision = len(found) / len(got) if got else 0.0
        recall = len(found) / len(correct)

        rr = 0.0  # reciprocal rank: 1 / position of first correct chunk
        for rank, i in enumerate(got, start=1):
            if i in correct:
                rr = 1 / rank
                break

        precisions.append(precision)
        recalls.append(recall)
        rrs.append(rr)

        if verbose:
            print(f"  got={got}  correct={sorted(correct)}  "
                  f"P={precision:.2f} R={recall:.2f} RR={rr:.2f}  | {item['question']}")

    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    mrr = sum(rrs) / len(rrs)
    f1 = 2 * avg_p * avg_r / (avg_p + avg_r) if (avg_p + avg_r) else 0.0
    return avg_p, avg_r, f1, mrr


if __name__ == "__main__":
    chunks = load_chunks("handbook.md")
    db = VectorDB()
    db.add(chunks)

    print("Per-question detail (k=3, no threshold):")
    evaluate(db, chunks, k=3, threshold=0.0, verbose=True)

    print("\n k  threshold | precision recall    F1    MRR")
    for k, thr in [(1, 0.0), (2, 0.0), (3, 0.0), (3, 0.70)]:
        p, r, f1, mrr = evaluate(db, chunks, k, thr)
        print(f" {k}    {thr:.2f}    |   {p:.2f}     {r:.2f}    {f1:.2f}   {mrr:.2f}")