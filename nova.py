"""
NOVA - Local AI Chatbot (v2)

A terminal-based conversational AI chatbot powered by Ollama and the
Llama Large Language Model. Everything runs locally on your own
machine - no API keys, no internet connection needed after the model
is downloaded, and no data leaves your computer.

New in v2:
    * Conversation history - NOVA remembers the current chat, so
      follow-up questions like "give an example of it" work.
    * PDF question answering - load a PDF (for example your class
      notes) and ask questions; NOVA answers from the document.

How it works:
    1. You type a prompt in the terminal.
    2. The prompt (with chat history) is sent to Ollama on localhost.
    3. Ollama passes the request to the Llama model.
    4. The model generates a response.
    5. The response is printed in the terminal.

    For PDF questions, the PDF text is split into chunks, each chunk
    is converted to an embedding using Ollama, and the chunks most
    similar to your question are given to the model as context
    (a simple local RAG pipeline).

Setup:
    1. Install Ollama from https://ollama.com
    2. Download the models:
           ollama pull llama3.1
           ollama pull nomic-embed-text
    3. Install the PDF library:
           pip install -r requirements.txt
    4. Run NOVA:
           python nova.py

Commands inside NOVA:
    /load <file.pdf>   Load a PDF and ask questions from it
    /clear             Clear the conversation history and loaded PDF
    exit               Quit
"""

import json
import math
import re
import sys
import urllib.error
import urllib.request

# Ollama runs a local server on this address by default.
OLLAMA_BASE = "http://localhost:11434"

# Change these if you pulled different models.
CHAT_MODEL = "llama3.1"
EMBED_MODEL = "nomic-embed-text"

SYSTEM_PROMPT = (
    "You are NOVA, a helpful local AI assistant. "
    "Answer clearly and simply. "
    "If document context is provided, answer using that context; "
    "if the answer is not in the context, say so honestly."
)


# ----------------------------------------------------------------------
# Ollama helpers
# ----------------------------------------------------------------------
def _post(path: str, payload: dict) -> dict:
    """POST JSON to the local Ollama server and return the JSON reply."""
    request = urllib.request.Request(
        OLLAMA_BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


def chat(history: list[dict]) -> str:
    """Send the conversation history to Ollama and return the reply."""
    data = _post(
        "/api/chat",
        {"model": CHAT_MODEL, "messages": history, "stream": False},
    )
    return data.get("message", {}).get("content", "").strip()


def embed(text: str) -> list[float]:
    """Convert text into an embedding vector using Ollama."""
    data = _post("/api/embeddings", {"model": EMBED_MODEL, "prompt": text})
    return data.get("embedding", [])


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """How similar two embedding vectors are (1.0 = identical meaning)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ----------------------------------------------------------------------
# PDF loading and retrieval (simple local RAG)
# ----------------------------------------------------------------------
def read_pdf(path: str) -> str:
    """Extract all text from a PDF file."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError(
            "pypdf is not installed. Run: pip install -r requirements.txt"
        )

    reader = PdfReader(path)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages).strip()


def split_into_chunks(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split long text into overlapping chunks for retrieval."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


class Document:
    """A loaded PDF: its text chunks plus their embeddings."""

    def __init__(self, path: str):
        self.path = path
        text = read_pdf(path)
        if not text:
            raise RuntimeError("No readable text found in that PDF.")
        self.chunks = split_into_chunks(text)
        self.embeddings = [embed(chunk) for chunk in self.chunks]

    def best_chunks(self, question: str, top_k: int = 3) -> list[str]:
        """Return the chunks most relevant to the question."""
        question_vector = embed(question)
        scored = [
            (cosine_similarity(question_vector, vector), chunk)
            for vector, chunk in zip(self.embeddings, self.chunks)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


# ----------------------------------------------------------------------
# Main chat loop
# ----------------------------------------------------------------------
def main() -> None:
    print("NOVA - Local AI Chatbot")
    print("Powered by Ollama (Llama model) - running locally")
    print("Commands: /load <file.pdf>  /clear  exit\n")

    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    document: Document | None = None

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNOVA: Goodbye!")
            break

        if not prompt:
            continue

        if prompt.lower() in {"exit", "quit", "bye"}:
            print("NOVA: Goodbye!")
            break

        if prompt.lower() == "/clear":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            document = None
            print("NOVA: Conversation history and loaded PDF cleared.\n")
            continue

        if prompt.lower().startswith("/load "):
            path = prompt[6:].strip().strip('"')
            try:
                document = Document(path)
            except FileNotFoundError:
                print(f"NOVA: I could not find the file: {path}\n")
                continue
            except (RuntimeError, urllib.error.URLError) as error:
                print(f"NOVA: Could not load the PDF. {error}\n")
                document = None
                continue
            print(
                f"NOVA: Loaded {path} "
                f"({len(document.chunks)} text chunks). "
                "Ask me anything from it.\n"
            )
            continue

        # If a PDF is loaded, add the most relevant chunks as context.
        user_content = prompt
        if document is not None:
            try:
                context = "\n\n".join(document.best_chunks(prompt))
                user_content = (
                    "Use the document context below to answer the question. "
                    "If the answer is not in the context, say so.\n\n"
                    f"--- Document context ---\n{context}\n"
                    f"--- End of context ---\n\nQuestion: {prompt}"
                )
            except urllib.error.URLError:
                pass  # Fall back to a normal chat answer.

        history.append({"role": "user", "content": user_content})

        try:
            reply = chat(history)
        except urllib.error.URLError:
            history.pop()  # Remove the unanswered question from history.
            print(
                "NOVA: I could not reach Ollama. Make sure Ollama is "
                "installed and running, and that you have pulled the "
                f"models: ollama pull {CHAT_MODEL} and "
                f"ollama pull {EMBED_MODEL}\n"
            )
            continue

        # Keep the clean question (without document context) in history.
        history[-1] = {"role": "user", "content": prompt}
        history.append({"role": "assistant", "content": reply})
        print(f"NOVA: {reply}\n")


if __name__ == "__main__":
    sys.exit(main())
