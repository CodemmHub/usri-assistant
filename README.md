# USRI Virtual Assistant (small test system)

A question-answering assistant for [USRI Lorry Body](https://www.usriengineers.lk/), a truck body maker in Sri Lanka. It was built for the Unit 7 discussion in CS 3308 Information Retrieval, to test three ideas on real website content:

1. Does searching by meaning (ColBERT) find better passages than searching by keywords (BM25)?
2. Does rewriting a follow-up question help the search?
3. How do answers change with and without retrieved passages (RAG)?

Everything is free and runs on your own computer. No API key is needed.

## How it works

```
Offline:  website pages -> 491 short passages -> one vector per word (ColBERT)

Online:   question
            -> rewrite it if it is a follow-up        (T5 trained on CANARD)
            -> score all passages with MaxSim         (ColBERTv2)
            -> give the best 3 to the language model  (Qwen2.5 1.5B)
            -> answer, plus the pages it used
```

| File | What it does |
|---|---|
| `build_passages.py` | Turns the site's content files into `data/passages.json` |
| `search.py` | BM25 and ColBERT search |
| `assistant.py` | Rewrites follow-up questions and writes answers |
| `evaluate.py` | Runs the 20 test questions and saves `results/results.json` |
| `clarify_test.py` | Tests whether a clarifying question helps the search |
| `app.py` | Web app: search comparison, follow-ups, RAG answers, results and chat |
| `ask.py` | Chat in the terminal |
| `data/questions.json` | Test questions, with the evidence a correct passage must contain |

## Run it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py   # the web app
python evaluate.py     # the test
python clarify_test.py # the clarifying question test
python ask.py          # chat in the terminal
```

The first run downloads about 4.5 GB of models. You need about 8 GB of memory. The online version of the app leaves out the chat, because the language models are too large for free hosting.

## Results

The questions and the evidence for each one were fixed before any search was run.

| Questions | Search | Right passage first | In top 3 | MRR@10 |
|---|---|---|---|---|
| Everyday words (8) | BM25 | 2 | 3 | 0.351 |
| | ColBERT | 4 | 4 | 0.584 |
| Exact terms (4) | BM25 | 3 | 3 | 0.781 |
| | ColBERT | 3 | 4 | 0.833 |
| Follow-ups, as typed (8) | BM25 | 2 | 3 | 0.369 |
| | ColBERT | 6 | 6 | 0.775 |
| Follow-ups, rewritten by T5 (8) | BM25 | 4 | 6 | 0.650 |
| | ColBERT | 6 | 8 | 0.875 |
| Follow-ups, rewritten by hand (8) | BM25 | 8 | 8 | 1.000 |
| | ColBERT | 7 | 8 | 0.938 |

**Clarifying questions.** Six unclear questions were searched as typed, then again with the customer's reply added. The exchanges in `data/clarify.json` were written by hand and fixed before the test.

| Search | Right passage first, before | After | In top 3, before | After |
|---|---|---|---|---|
| BM25 | 1 of 6 | 5 of 6 | 3 of 6 | 5 of 6 |
| ColBERT | 3 of 6 | 5 of 6 | 5 of 6 | 6 of 6 |

BM25 took 0.2 ms per question and ColBERT 40 ms, on a MacBook Air M1 with 8 GB of memory.

## Limits

- 20 questions on one website show how the methods behave. They do not prove that one is better in general.
- The questions were written by the project, not taken from real customers.
- Many pages repeat the same facts, so some questions have several correct passages.
- ColBERT is scored without the compression from the ColBERTv2 paper, because 491 passages do not need it.
- The language model is very small. A larger one would make fewer mistakes, but could still be given the wrong passage.

## Content and models

The website text belongs to USRI Lorry Body (Pvt) Ltd. Models: [ColBERTv2](https://huggingface.co/colbert-ir/colbertv2.0), [T5 CANARD](https://huggingface.co/castorini/t5-base-canard), [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
