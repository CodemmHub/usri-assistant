"""Web app for the assistant: streamlit run app.py

The search runs live. The answers in "With and without RAG" are the saved ones
from evaluate.py, so they match the reported results. The live chat needs about
8 GB of memory, so it only appears when the app runs on your own computer.
"""
import json
from pathlib import Path

import streamlit as st

from search import BM25Search, ColBERTSearch, load_passages, top

HERE = Path(__file__).parent
# Streamlit Community Cloud keeps apps in this folder. Its free memory is too
# small for the language models, so the chat is switched off there.
ONLINE = HERE.is_relative_to("/mount/src")

EXAMPLES = [
    "Are you open at the weekend?",
    "Can I swap mine for another one?",
    "Can you fix my truck after a crash?",
    "What is the capacity of the USE 1109?",
    "Do I have to pay the full amount before you start?",
]

st.set_page_config(page_title="USRI Virtual Assistant", page_icon="🚚", layout="wide")


# cache_resource loads each model once and shares it between all visitors.
@st.cache_resource(show_spinner="Reading 491 passages with ColBERT. This takes a minute the first time...")
def load_search():
    passages = load_passages()
    return passages, {"BM25": BM25Search(passages), "ColBERT": ColBERTSearch(passages)}


@st.cache_resource(show_spinner="Loading the language models...")
def load_chat():
    from assistant import Rewriter, Writer
    return Rewriter(), Writer()


@st.cache_data
def load_results():
    return json.loads((HERE / "results" / "results.json").read_text(encoding="utf-8"))


def show_passages(found):
    for rank, p in enumerate(found, 1):
        with st.container(border=True):
            st.markdown(f"**{rank}.** `{p['page']}`")
            st.text(p["text"])


def search(name, query, k=3):
    return [passages[i] for i in top(engines[name], query, k)]


passages, engines = load_search()
results = load_results()

st.title("USRI Virtual Assistant")
st.write(
    "A small question-answering system built on the website of USRI Lorry Body, "
    "a truck body maker in Sri Lanka. It compares keyword search with neural search, "
    "and shows what query rewriting and RAG change."
)

names = ["Search", "Follow-up questions", "With and without RAG", "Test results"]
if not ONLINE:
    names.append("Chat")
tabs = dict(zip(names, st.tabs(names)))

with tabs["Search"]:
    st.subheader("Keyword search and neural search, side by side")
    st.write("BM25 matches words. ColBERT compares the meaning of every word in its sentence.")
    example = st.selectbox("Pick an example", EXAMPLES)
    typed = st.text_input("Or type your own question")
    query = typed.strip() or example
    st.markdown(f"Top 3 passages for: **{query}**")
    for column, name in zip(st.columns(2), engines):
        with column:
            st.markdown(f"#### {name}")
            show_passages(search(name, query))

with tabs["Follow-up questions"]:
    st.subheader("Why a follow-up must be rewritten before searching")
    st.write(
        "The search engine has no memory. A T5 model uses the earlier question to "
        "turn a follow-up into one that makes sense alone."
    )
    questions = json.loads((HERE / "data" / "questions.json").read_text(encoding="utf-8"))
    follow_ups = {q["question"]: q["history"][0] for q in questions if q["type"] == "follow-up"}
    # Saved rewrites come in the same order as the questions they belong to.
    rewrites = [r["query"] for r in results["ranks"]
                if r["version"] == "rewritten by T5" and r["engine"] == "ColBERT"]
    rewritten = dict(zip(follow_ups, rewrites))
    choice = st.selectbox(
        "Pick a conversation", list(follow_ups),
        format_func=lambda q: f"{follow_ups[q]}  →  {q}",
    )
    name = st.radio("Search with", list(engines), index=1, horizontal=True)
    for column, label, text in zip(
        st.columns(2), ("As typed", "Rewritten by T5"), (choice, rewritten[choice])
    ):
        with column:
            st.markdown(f"#### {label}")
            st.info(text)
            show_passages(search(name, text, 1))

with tabs["With and without RAG"]:
    st.subheader("The same model, with and without the website")
    st.write(
        "Saved answers from Qwen2.5 1.5B, a small open model. With RAG it reads the "
        "three best ColBERT passages first. **The answers without RAG are often made "
        "up and are not information from USRI.**"
    )
    answers = {a["question"]: a for a in results["answers"]}
    item = answers[st.selectbox("Pick a question", list(answers))]
    for column, label in zip(st.columns(2), ("without RAG", "with RAG")):
        with column:
            st.markdown(f"#### {label[0].upper() + label[1:]}")
            with st.container(border=True):
                st.text(item[label]["answer"])
            st.caption(f"The model read {item[label]['tokens read']} tokens.")
    with st.expander("Passages the model was given"):
        for text in item["passages"]:
            st.text(text)
            st.divider()

with tabs["Test results"]:
    st.subheader("20 questions, fixed before any search was run")
    st.dataframe(
        [{
            "Questions": row["type"].capitalize(),
            "Version": row["version"],
            "Search": row["engine"],
            "Right passage first": f"{row['right passage first']} of {row['questions']}",
            "In top 3": f"{row['right passage in top 3']} of {row['questions']}",
            "MRR@10": f"{row['MRR@10']:.3f}",
        } for row in results["summary"]],
        hide_index=True, width="stretch",
    )
    ms = results["ms per question"]
    st.write(f"Average search time: BM25 {ms['BM25']} ms, ColBERT {ms['ColBERT']} ms.")
    st.caption(
        "20 questions on one website show how the methods behave. They do not prove "
        "that one is better in general."
    )

if not ONLINE:
    with tabs["Chat"]:
        st.subheader("Chat with the assistant")
        st.write("Runs on your computer. The first start downloads about 4 GB of models.")
        if st.button("Start the chat"):
            st.session_state.chat = []
        if "chat" in st.session_state:
            rewriter, writer = load_chat()
            for turn in st.session_state.chat:
                st.chat_message("user").write(turn["question"])
                with st.chat_message("assistant"):
                    st.text(turn["answer"])
                    st.caption(f"Searched for: {turn['searched']}  |  Pages: {turn['pages']}")
            with st.form("ask", clear_on_submit=True):
                question = st.text_input("Your question")
                sent = st.form_submit_button("Ask")
            if sent and question.strip():
                history = [t["searched"] for t in st.session_state.chat]
                with st.spinner("Searching and writing..."):
                    full = rewriter.rewrite(history, question) if history else question
                    found = search("ColBERT", full)
                    answer, _ = writer.answer(full, found)
                st.session_state.chat.append({
                    "question": question, "searched": full, "answer": answer,
                    "pages": ", ".join(dict.fromkeys(p["page"] for p in found)),
                })
                st.rerun()
