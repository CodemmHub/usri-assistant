"""Runs the fixed test questions and writes everything to the results folder.

A passage counts as correct when it contains the evidence written down in
data/questions.json. The questions and evidence were fixed before any search
was run, so neither method could be favoured by accident.
"""
import json
import re
import time
from pathlib import Path

import numpy as np

from assistant import Rewriter, Writer
from search import DATA, BM25Search, ColBERTSearch, load_passages, top

RESULTS = Path(__file__).parent / "results"
# Questions answered with and without RAG (chosen before running).
RAG_QUESTIONS = [
    "What is the capacity of the USE 1109?",
    "Are you open at the weekend?",
    "Do I have to pay the full amount before you start?",
    "How much does a 19 ft aluminium lorry body cost?",   # the site gives no price
]


def first_correct(engine, query, correct):
    """Rank of the first correct passage (1 = top)."""
    order = np.argsort(-engine.scores(query), kind="stable")
    return next(rank for rank, i in enumerate(order, 1) if i in correct)


def summary(ranks):
    ranks = np.array(ranks)
    return {
        "questions": len(ranks),
        "right passage first": int((ranks == 1).sum()),
        "right passage in top 3": int((ranks <= 3).sum()),
        # MRR@10: 1 for first place, 0.5 for second... 0 if below tenth.
        "MRR@10": round(float(np.where(ranks <= 10, 1 / ranks, 0).mean()), 3),
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    passages = load_passages()
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    start = time.time()
    engines = {"BM25": BM25Search(passages)}
    engines["ColBERT"] = ColBERTSearch(passages)
    print(f"{len(passages)} passages indexed in {time.time() - start:.0f} s")
    rewriter = Rewriter()

    rows = []
    for q in questions:
        correct = {
            i for i, p in enumerate(passages)
            if all(re.search(e, p["text"], re.I) for e in q["evidence"])
        }
        assert correct, f"no passage answers: {q['question']}"
        versions = {"as typed": q["question"]}
        if q["type"] == "follow-up":
            versions["rewritten by T5"] = rewriter.rewrite(q["history"], q["question"])
            versions["rewritten by hand"] = q["full_question"]
        for version, text in versions.items():
            for name, engine in engines.items():
                rows.append({
                    "type": q["type"], "version": version, "engine": name,
                    "query": text, "rank": first_correct(engine, text, correct),
                    "top passage": passages[top(engine, text, 1)[0]]["text"][:160],
                })

    table = []
    for kind, version in dict.fromkeys((r["type"], r["version"]) for r in rows):
        for name in engines:
            ranks = [r["rank"] for r in rows
                     if (r["type"], r["version"], r["engine"]) == (kind, version, name)]
            table.append({"type": kind, "version": version, "engine": name, **summary(ranks)})

    # Average time to search all passages for one question.
    timing = {}
    for name, engine in engines.items():
        start = time.time()
        for q in questions:
            engine.scores(q["question"])
        timing[name] = round((time.time() - start) / len(questions) * 1000, 1)

    for t in table:
        print(f"{t['type']:15} {t['version']:18} {t['engine']:8} first {t['right passage first']}/{t['questions']}"
              f"  top 3 {t['right passage in top 3']}/{t['questions']}  MRR@10 {t['MRR@10']:.3f}")
    print("ms per question:", timing)

    # The slow part, so each answer is printed as soon as it is ready.
    print("\nWriting answers with and without RAG...", flush=True)
    writer, answers = Writer(), []
    for question in RAG_QUESTIONS:
        found = [passages[i] for i in top(engines["ColBERT"], question)]
        item = {"question": question, "passages": [p["text"] for p in found]}
        for label, context in (("without RAG", None), ("with RAG", found)):
            start = time.time()
            text, tokens = writer.answer(question, context)
            item[label] = {"answer": text, "tokens read": tokens,
                           "seconds": round(time.time() - start, 1)}
            print(f"\nQ: {question}\n  {label} ({tokens} tokens, {item[label]['seconds']} s): {text}", flush=True)
        answers.append(item)

    out = {"summary": table, "ms per question": timing, "answers": answers, "ranks": rows}
    (RESULTS / "results.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
