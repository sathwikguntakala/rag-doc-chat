"""Retrieval evaluation. A question is a 'hit@k' if any of the top-k retrieved chunks comes
from the expected source AND expected page.

Run:  python -m rag.evaluate --docs eval/sample_docs --questions eval/questions.json --embedder sbert
"""
import argparse
import json
from pathlib import Path

from .config import Config
from .pipeline import RAGPipeline


def evaluate(pipe: RAGPipeline, questions: list[dict], ks=(1, 3, 5)) -> dict:
    hits = {k: 0 for k in ks}
    rr_total = 0.0
    misses = []
    max_k = max(ks)
    for item in questions:
        results = pipe.retrieve(item["q"], k=max_k)
        rank = next(
            (i for i, r in enumerate(results, start=1)
             if r["source"] == item["source"] and r["page"] == item["page"]),
            None,
        )
        for k in ks:
            if rank is not None and rank <= k:
                hits[k] += 1
        rr_total += 1.0 / rank if rank else 0.0
        if rank is None or rank > 1:
            misses.append({"q": item["q"], "expected_page": item["page"], "rank": rank})
    n = len(questions)
    return {
        "n_questions": n,
        **{f"hit@{k}": hits[k] / n for k in ks},
        "mrr": rr_total / n,
        "not_ranked_first": misses,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="eval/sample_docs")
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--embedder", default=None, help="sbert or tfidf (default from config)")
    ap.add_argument("--out", default=None, help="optional path to write the JSON report")
    args = ap.parse_args()

    cfg = Config(llm_provider="none")
    if args.embedder:
        cfg.embedder = args.embedder
    pipe = RAGPipeline(cfg)
    n_chunks = pipe.ingest_directory(args.docs)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    report = evaluate(pipe, questions)
    report["embedder"] = cfg.embedder
    report["n_chunks"] = n_chunks

    print(f"Embedder: {cfg.embedder} | chunks: {n_chunks} | questions: {report['n_questions']}")
    for key in ("hit@1", "hit@3", "hit@5", "mrr"):
        print(f"  {key:6s} {report[key]:.2%}" if key != "mrr" else f"  mrr    {report[key]:.3f}")
    if report["not_ranked_first"]:
        print("Not ranked first:")
        for m in report["not_ranked_first"]:
            print(f"  - (expected p.{m['expected_page']}, found rank {m['rank']}) {m['q']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
