import argparse
import os
import sys
from operator import add
from typing import Annotated, Callable, Dict, Sequence, TypedDict


SYSTEM_PROMPT = """
You are a retrieval-augmented assistant for the supplied PDF.
Answer the user's question using retrieved document passages.
If the information is not in the passages, say that it is not present.
Do not invent facts. Cite document numbers when possible.
""".strip()


class AgentState(TypedDict):
    messages: Annotated[Sequence[object], add]


def format_documents(documents):
    if not documents:
        return "Nothing found"

    return "\n\n".join(
        f"Document {index}:\n{document.page_content}"
        for index, document in enumerate(documents, start=1)
    )


def load_pdf(pdf_path):
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    from langchain_community.document_loaders import PyPDFLoader

    pages = PyPDFLoader(os.path.abspath(pdf_path)).load()
    if not pages:
        raise ValueError(f"No readable pages found in PDF: {pdf_path}")
    return pages


def split_documents(pages, chunk_size=1000, chunk_overlap=200):
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("The PDF did not produce any text chunks")
    return chunks


def create_vectorstore(pages, persist_directory, collection_name="Chroma_db"):
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    os.makedirs(persist_directory, exist_ok=True)
    chunks = split_documents(pages)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=os.path.abspath(persist_directory),
        collection_name=collection_name,
    )


def make_retriever_tool(retriever):
    from langchain_core.tools import tool

    @tool
    def retriever_tool(query: str) -> str:
        """Search the PDF datastore and return matching information."""
        return format_documents(retriever.invoke(query))

    return retriever_tool


def should_continue(state):
    result = state["messages"][-1]
    tool_calls = getattr(result, "tool_calls", None)
    return bool(tool_calls)


def execute_tool_calls(state, tools_dict):
    from langchain_core.messages import ToolMessage

    results = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_name = tool_call["name"]
        query = tool_call["args"].get("query", "")

        if tool_name not in tools_dict:
            content = f"Incorrect tool name: {tool_name}"
        else:
            content = tools_dict[tool_name].invoke({"query": query})

        results.append(
            ToolMessage(
                tool_call_id=tool_call["id"],
                name=tool_name,
                content=str(content),
            )
        )
    return {"messages": results}


def build_rag_agent(retriever):
    from langchain_core.messages import SystemMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, StateGraph

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    tools = [make_retriever_tool(retriever)]
    tools_dict = {tool.name: tool for tool in tools}
    bound_llm = llm.bind_tools(tools)

    def call_llm(state):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
        return {"messages": [bound_llm.invoke(messages)]}

    def take_action(state):
        return execute_tool_calls(state, tools_dict)

    graph = StateGraph(AgentState)
    graph.add_node("llm", call_llm)
    graph.add_node("retriever_agent", take_action)
    graph.add_conditional_edges(
        "llm",
        should_continue,
        {True: "retriever_agent", False: END},
    )
    graph.add_edge("retriever_agent", "llm")
    graph.set_entry_point("llm")
    return graph.compile()


def ask(rag_agent, question):
    from langchain_core.messages import HumanMessage

    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty")

    result = rag_agent.invoke({"messages": [HumanMessage(content=question)]})
    return result["messages"][-1].content


def running_agent(rag_agent, input_func=input, output_func=print):
    output_func("\n=== RAG AGENT ===")

    while True:
        user_input = input_func("\nWhat is your question: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            output_func("Please enter a question.")
            continue

        try:
            answer = ask(rag_agent, user_input)
        except Exception as error:
            output_func(f"Error: {error}")
            continue

        output_func("\n=== ANSWER ===")
        output_func(answer)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ask questions about a PDF")
    parser.add_argument(
        "pdf",
        nargs="?",
        default="some_pdf_file.pdf",
        help="Path to the source PDF",
    )
    parser.add_argument(
        "--persist-directory",
        default=os.environ.get("RAG_PERSIST_DIRECTORY", "chroma_db"),
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("RAG_COLLECTION", "Chroma_db"),
    )
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to a .env file or environment."
        )

    pages = load_pdf(args.pdf)
    vectorstore = create_vectorstore(
        pages,
        persist_directory=args.persist_directory,
        collection_name=args.collection,
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )
    running_agent(build_rag_agent(retriever))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
