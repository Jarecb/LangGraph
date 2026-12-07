# LangGraph Python Experiments

This project contains LangGraph experiments in Python:

- `main.py` demonstrates a small stateful arithmetic workflow. It routes an addition or subtraction operation through LangGraph nodes and writes the generated graph to `graph.png`.
- `langgraph_rag.py` provides an interactive retrieval-augmented generation (RAG) application for PDF documents. It loads a PDF, splits and embeds its text in Chroma, retrieves relevant passages, and uses GPT-4o to produce grounded answers.

## Tech stack

- Python 3.12
- LangGraph
- LangChain
- OpenAI Chat and embeddings
- Chroma vector database
- PyPDF
- python-dotenv
- pytest
- Behave (Cucumber-style testing)

## Prerequisites

- Python 3.12 or a compatible Python version
- An OpenAI API key for the RAG application
- A PDF document for PDF question answering

## Build and setup

The repository includes a Windows virtual environment, but dependencies can be installed in the existing environment:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For a new virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set the key locally:

```dotenv
OPENAI_API_KEY=your-api-key
RAG_PERSIST_DIRECTORY=chroma_db
RAG_COLLECTION=Chroma_db
```

Do not commit `.env`; it is intentionally excluded by `.gitignore`.

## Run

Run the arithmetic LangGraph demo:

```powershell
.\.venv\Scripts\python.exe main.py
```

This creates `graph.png` and prints the arithmetic result.

Run the PDF RAG application:

```powershell
.\.venv\Scripts\python.exe langgraph_rag.py .\some_pdf_file.pdf
```

You can omit the PDF argument to use `some_pdf_file.pdf` from the current directory:

```powershell
.\.venv\Scripts\python.exe langgraph_rag.py
```

Enter a question at the prompt. Enter `exit` or `quit` to stop.

Optional command arguments:

```powershell
.\.venv\Scripts\python.exe langgraph_rag.py .\document.pdf --persist-directory .\chroma_db --collection Chroma_db
```

## Test

Run the pytest unit tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the Behave Cucumber scenarios:

```powershell
.\.venv\Scripts\python.exe -m behave
```

## Project structure

```text
main.py                 Arithmetic LangGraph demo
langgraph_rag.py        PDF retrieval and question-answering application
tests/                  pytest unit tests
features/               Behave feature files and step definitions
requirements.txt        Python dependencies
.env.example            Local environment variable template
graph.png               Generated LangGraph workflow image
```
