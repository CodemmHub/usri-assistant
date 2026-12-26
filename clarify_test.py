"""Does asking a clarifying question help the search? python clarify_test.py

Each unclear question is searched twice: as typed, and again with the customer's
reply added. The questions, replies and evidence in data/clarify.json were
written by hand and fixed before this test was run.
"""
import json
import re
from pathlib import Path

from evaluate import first_correct
from search import DATA, BM25Search, ColBERTSearch, load_passages, top


def main():
    passages = load_passages()
    engines = {"BM25": BM25Search(passages), "ColBERT": ColBERTSearch(passages)}
    rows = []
    for item in json.loads((DATA / "clarify.json").read_text(encoding="utf-8")):
        correct = {
            i for i, p in enumerate(passages)
            if all(re.search(e, p["text"], re.I) for e in item["evidence"])
        }
        assert correct, f"no passage answers: {item['question']}"
        clarified = f"{item['question']} {item['reply']}"
        for name, engine in engines.items():
            row = {"engine": name, "question": item["question"], "clarified": clarified}
            for label, text in (("before", item["question"]), ("after", clarified)):
                row[f"rank {label}"] = first_correct(engine, text, correct)
                row[f"top {label}"] = passages[top(engine, text, 1)[0]]["text"][:160]
            rows.append(row)
            print(f"{name:8} rank {row['rank before']:>3} -> {row['rank after']:>3}  {clarified}")

    for name in engines:
        own = [r for r in rows if r["engine"] == name]
        for label in ("before", "after"):
            ranks = [r[f"rank {label}"] for r in own]
            print(f"{name:8} {label:6} first {sum(r == 1 for r in ranks)}/{len(ranks)}"
                  f"  top 3 {sum(r <= 3 for r in ranks)}/{len(ranks)}")
    out = Path(__file__).parent / "results" / "clarify.json"
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
