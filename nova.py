"""
NOVA - Local AI Chatbot

A terminal-based conversational AI chatbot powered by Ollama and the
Llama Large Language Model. Everything runs locally on your own
machine - no API keys, no internet connection needed after the model
is downloaded, and no data leaves your computer.

How it works:
    1. You type a prompt in the terminal.
    2. The prompt is sent to Ollama running on localhost.
    3. Ollama passes the request to the Llama model.
    4. The model generates a response.
    5. The response is printed in the terminal.

Setup:
    1. Install Ollama from https://ollama.com
    2. Download the model:  ollama pull llama3.1
    3. Run NOVA:            python nova.py
"""

import json
import sys
import urllib.error
import urllib.request

# Ollama runs a local server on this address by default.
OLLAMA_URL = "http://localhost:11434/api/generate"

# Change this if you pulled a different model, e.g. "llama3.2" or "mistral".
MODEL = "llama3.1"


def ask_nova(prompt: str) -> str:
    """Send a prompt to the local Ollama server and return the reply."""
    payload = json.dumps(
        {
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request) as response:
        data = json.loads(response.read().decode("utf-8"))

    return data.get("response", "").strip()


def main() -> None:
    print("NOVA - Local AI Chatbot")
    print("Powered by Ollama (Llama model) - running locally")
    print("Type 'exit' to quit.\n")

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

        try:
            reply = ask_nova(prompt)
        except urllib.error.URLError:
            print(
                "NOVA: I could not reach Ollama. "
                "Make sure Ollama is installed and running, "
                f"and that you have pulled the model: ollama pull {MODEL}"
            )
            continue

        print(f"NOVA: {reply}\n")


if __name__ == "__main__":
    sys.exit(main())
