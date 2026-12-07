import os
from types import SimpleNamespace

import pytest

import langgraph_rag


def test_format_documents_returns_empty_message():
    assert langgraph_rag.format_documents([]) == "Nothing found"


def test_format_documents_numbers_documents():
    documents = [
        SimpleNamespace(page_content="first"),
        SimpleNamespace(page_content="second"),
    ]

    result = langgraph_rag.format_documents(documents)

    assert result == "Document 1:\nfirst\n\nDocument 2:\nsecond"


def test_load_pdf_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        langgraph_rag.load_pdf(str(tmp_path / "missing.pdf"))


def test_load_pdf_loads_pages(monkeypatch, tmp_path):
    pdf = tmp_path / "document.pdf"
    pdf.write_bytes(b"%PDF")
    pages = [SimpleNamespace(page_content="page")]

    class Loader:
        def __init__(self, path):
            self.path = path

        def load(self):
            return pages

    monkeypatch.setitem(
        __import__("sys").modules,
        "langchain_community.document_loaders",
        SimpleNamespace(PyPDFLoader=Loader),
    )
    monkeypatch.setattr(
        langgraph_rag,
        "load_pdf",
        langgraph_rag.load_pdf,
        raising=False,
    )

    # Exercise the real import path by injecting the package submodule.
    community = __import__("types").ModuleType("langchain_community")
    loaders = __import__("types").ModuleType("langchain_community.document_loaders")
    loaders.PyPDFLoader = Loader
    monkeypatch.setitem(__import__("sys").modules, "langchain_community", community)
    monkeypatch.setitem(
        __import__("sys").modules,
        "langchain_community.document_loaders",
        loaders,
    )

    assert langgraph_rag.load_pdf(str(pdf)) == pages


def test_load_pdf_rejects_empty_pdf(monkeypatch, tmp_path):
    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"%PDF")

    class Loader:
        def __init__(self, path):
            pass

        def load(self):
            return []

    community = __import__("types").ModuleType("langchain_community")
    loaders = __import__("types").ModuleType("langchain_community.document_loaders")
    loaders.PyPDFLoader = Loader
    monkeypatch.setitem(__import__("sys").modules, "langchain_community", community)
    monkeypatch.setitem(
        __import__("sys").modules,
        "langchain_community.document_loaders",
        loaders,
    )

    with pytest.raises(ValueError, match="No readable pages"):
        langgraph_rag.load_pdf(str(pdf))


def test_should_continue_detects_tool_calls():
    message = SimpleNamespace(tool_calls=[{"name": "retriever_tool"}])
    assert langgraph_rag.should_continue({"messages": [message]}) is True


def test_should_continue_is_false_without_tool_calls():
    message = SimpleNamespace(tool_calls=[])
    assert langgraph_rag.should_continue({"messages": [message]}) is False


def test_execute_tool_calls_handles_known_and_unknown_tools(monkeypatch):
    tool_message_module = __import__("types").ModuleType("langchain_core.messages")

    class ToolMessage:
        def __init__(self, tool_call_id, name, content):
            self.tool_call_id = tool_call_id
            self.name = name
            self.content = content

    tool_message_module.ToolMessage = ToolMessage
    core = __import__("types").ModuleType("langchain_core")
    monkeypatch.setitem(__import__("sys").modules, "langchain_core", core)
    monkeypatch.setitem(
        __import__("sys").modules,
        "langchain_core.messages",
        tool_message_module,
    )

    known = SimpleNamespace(invoke=lambda args: "retrieved text")
    state = {
        "messages": [
            SimpleNamespace(
                tool_calls=[
                    {"id": "1", "name": "retriever_tool", "args": {"query": "topic"}},
                    {"id": "2", "name": "missing", "args": {"query": "topic"}},
                ]
            )
        ]
    }

    result = langgraph_rag.execute_tool_calls(
        state,
        {"retriever_tool": known},
    )

    assert result["messages"][0].content == "retrieved text"
    assert result["messages"][1].content == "Incorrect tool name: missing"


def test_ask_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        langgraph_rag.ask(SimpleNamespace(), "   ")


def test_running_agent_exits(monkeypatch):
    outputs = []
    answers = iter([])

    def input_func(prompt):
        return "quit"

    langgraph_rag.running_agent(
        SimpleNamespace(),
        input_func=input_func,
        output_func=outputs.append,
    )
    assert outputs == ["\n=== RAG AGENT ==="]


def test_main_requires_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setitem(
        __import__("sys").modules,
        "dotenv",
        SimpleNamespace(load_dotenv=lambda: True),
    )

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        langgraph_rag.main([str(tmp_path / "document.pdf")])
