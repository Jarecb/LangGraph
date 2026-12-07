from pathlib import Path
from types import SimpleNamespace

import pytest
from behave import given, then, when

import langgraph_rag


@given("two retrieved PDF passages")
def two_passages(context):
    context.documents = [
        SimpleNamespace(page_content="first passage"),
        SimpleNamespace(page_content="second passage"),
    ]


@when("the passages are formatted")
def format_passages(context):
    context.result = langgraph_rag.format_documents(context.documents)


@then('the answer contains "{text}"')
def answer_contains(context, text):
    assert text in context.result


@given("a PDF path that does not exist")
def missing_pdf(context):
    context.pdf = str(Path(__file__).parent / "missing.pdf")


@when("the PDF is loaded")
def load_pdf(context):
    try:
        langgraph_rag.load_pdf(context.pdf)
    except Exception as error:
        context.error = error


@then('the application reports "{text}"')
def reports_error(context, text):
    assert text in str(context.error)


@given("a RAG agent")
def rag_agent(context):
    context.agent = SimpleNamespace()


@when("I ask an empty question")
def ask_empty(context):
    try:
        langgraph_rag.ask(context.agent, "  ")
    except Exception as error:
        context.error = error


@given("a RAG chat session")
def chat_session(context):
    context.outputs = []
    context.input_values = iter(["quit"])


@when('I enter "quit"')
def enter_quit(context):
    langgraph_rag.running_agent(
        SimpleNamespace(),
        input_func=lambda prompt: next(context.input_values),
        output_func=context.outputs.append,
    )


@then("the chat session ends")
def chat_ends(context):
    assert context.outputs
