# NOVA — Local AI Chatbot

A terminal-based conversational AI chatbot powered by [Ollama](https://ollama.com) and the Llama Large Language Model. NOVA runs **100% locally** — no API keys, no cloud, and no data leaves your machine.

## About

NOVA is a personal AI learning project that explores the fundamentals of Generative AI and locally running Large Language Models (LLMs). It lets you chat with a Llama model through a simple terminal interface.

## Features

- Terminal-based conversational interface
- Local LLM execution using Ollama
- AI-generated responses using Llama
- **Conversation history** — follow-up questions work, NOVA remembers the chat
- **PDF question answering** — load a PDF (e.g. class notes) and ask questions from it, using local embeddings and retrieval (simple RAG)
- No internet or API key needed after setup

## Tech Stack

- Python
- Ollama
- Llama LLM
- Command-Line Interface

## How It Works

1. You enter a prompt in the terminal.
2. The application sends the prompt to Ollama on `localhost:11434`.
3. Ollama passes the request to the Llama model.
4. The model generates a response.
5. The response is displayed in the terminal.

## Setup

1. Install Ollama from [ollama.com](https://ollama.com)
2. Download the models:

   ```bash
   ollama pull llama3.1
   ollama pull nomic-embed-text
   ```

3. Install the PDF library:

   ```bash
   pip install -r requirements.txt
   ```

4. Run NOVA:

   ```bash
   python nova.py
   ```

5. Type your message and press Enter. Type `exit` to quit.

## Commands

| Command | What it does |
| --- | --- |
| `/load <file.pdf>` | Load a PDF and ask questions from it |
| `/clear` | Clear conversation history and the loaded PDF |
| `exit` | Quit NOVA |

> Using a different model? Change the `MODEL` value at the top of `nova.py` (for example `llama3.2` or `mistral`) after pulling it with Ollama.

## Example

```text
NOVA - Local AI Chatbot
Powered by Ollama (Llama model) - running locally
Type 'exit' to quit.

You: What is machine learning?
NOVA: Machine learning is a part of AI where computers learn patterns
from data and improve without being explicitly programmed for every task.
```

## Project Objective

To gain practical experience with Generative AI, understand LLM integration, and explore local AI model deployment.

## Future Improvements

- Graphical user interface
- Voice interaction
- Support for more document types (Word, text files)

---

Built by [Vishnujith PP](https://www.linkedin.com/in/vishnujith-pp-211a76340/) — personal project.
