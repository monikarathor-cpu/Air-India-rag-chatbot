import argparse
import csv
import json
from pathlib import Path


def score_sources(retrieved, relevant, k):
    # Each returned chunk occupies one rank. Count each relevant file only once.
    found = set(retrieved[:k]) & set(relevant)
    precision = len(found) / k
    recall = len(found) / len(set(relevant))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"precision_at_k": precision, "recall_at_k": recall, "f1_at_k": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval_questions.jsonl")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k must be positive")
    rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(not r.get("question") or not r.get("relevant_sources") for r in rows):
        parser.error("Each row needs a question and a nonempty relevant_sources list.")
    from rag import RagChatbot
    bot = RagChatbot()
    results = []
    for row in rows:
        hits = bot.retrieve(row["question"], args.k)
        sources = [meta["source"] for _, meta in hits]
        results.append({"question": row["question"], **score_sources(sources, row["relevant_sources"], args.k)})
    output = Path("results")
    output.mkdir(exist_ok=True)
    with (output / "per_question.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    summary = {"questions": len(results), "k": args.k,
        "macro_mean": {key: sum(r[key] for r in results) / len(results) for key in ("precision_at_k", "recall_at_k", "f1_at_k")}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
