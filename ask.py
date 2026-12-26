"""Chat with the assistant in the terminal: python ask.py"""
from assistant import Rewriter, Writer
from search import ColBERTSearch, load_passages, top


def main():
    print("Loading the models (the first run downloads about 4.5 GB)...")
    passages = load_passages()
    search, rewriter, writer = ColBERTSearch(passages), Rewriter(), Writer()
    history = []
    print('Ask about USRI lorry bodies. Type "quit" to stop.')
    while (question := input("\nYou: ").strip()).lower() not in ("quit", "exit", ""):
        # The search engine has no memory, so a follow-up is rewritten first.
        full = rewriter.rewrite(history, question) if history else question
        if full != question:
            print(f"(searching for: {full})")
        found = [passages[i] for i in top(search, full)]
        answer, _ = writer.answer(full, found)
        print(f"Assistant: {answer}")
        print("Pages used:", ", ".join(dict.fromkeys(p["page"] for p in found)))
        history.append(full)


if __name__ == "__main__":
    main()
