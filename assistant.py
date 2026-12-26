"""The two language model steps: rewriting follow-ups and writing answers.

Both models are free and run on your own computer. No API key is needed.
"""
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

REWRITER = "castorini/t5-base-canard"       # trained to rewrite follow-up questions
WRITER = "Qwen/Qwen2.5-1.5B-Instruct"       # small chat model that fits on a laptop


class Rewriter:
    """Turns "Does it cover repairs?" into a question that makes sense alone."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(REWRITER)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(REWRITER).eval()

    @torch.no_grad()
    def rewrite(self, history, question):
        # The model was trained on turns joined by "|||", newest last.
        text = " ||| ".join(history + [question])
        ids = self.tok(text, return_tensors="pt", truncation=True, max_length=512)
        out = self.model.generate(**ids, max_new_tokens=64, num_beams=5)
        return self.tok.decode(out[0], skip_special_tokens=True)


class Writer:
    """Answers a question, with or without passages from the website."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(WRITER)
        # Apple chips run this model far faster on their graphics part (MPS).
        # Their processor can be extremely slow with the bfloat16 format.
        if torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float16
        else:
            self.device, dtype = "cpu", torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(WRITER, dtype=dtype)
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def answer(self, question, passages=None):
        """Returns the answer and how many tokens the model had to read."""
        system = "You are the customer assistant of USRI Lorry Body in Sri Lanka. Answer in at most three sentences."
        user = question
        if passages:
            system += (
                " Use only the passages given. If they do not contain the answer,"
                " say you do not know and suggest contacting the company."
            )
            user = "Passages:\n" + "\n\n".join(
                f"[{i}] {p['text']}" for i, p in enumerate(passages, 1)
            ) + f"\n\nQuestion: {question}"
        chat = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        # do_sample=False gives the same answer on every run.
        out = self.model.generate(**ids, max_new_tokens=160, do_sample=False)
        read = ids["input_ids"].shape[1]
        return self.tok.decode(out[0][read:], skip_special_tokens=True).strip(), read
