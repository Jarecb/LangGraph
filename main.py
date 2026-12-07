import os
from typing import TypedDict

from langgraph.constants import START, END
from langgraph.graph import StateGraph


class AgentState(TypedDict):
    number1: int
    operation: str
    number2: int
    finalNumber: str


def confirmation(state: AgentState) -> AgentState:
    """Confirm question"""
    state["finalNumber"] = f"{state["number1"]} {state["operation"]} {state["number2"]} = "

    return state


def adder(state: AgentState) -> AgentState:
    """Adds numbers"""
    result = state["number1"] + state["number2"]
    state["finalNumber"] = f"{state["finalNumber"]}{result}"

    return state


def subtractor(state: AgentState) -> AgentState:
    """Subtracts numbers"""
    result = state["number1"] - state["number2"]
    state["finalNumber"] = f"{state["finalNumber"]}{result}"

    return state


def decide_next_node(state: AgentState) -> AgentState:
    """Decides action"""
    if state["operation"] == "+":
        return "add_operation"
    elif state["operation"] == "-":
        return "sub_operation"


graph = StateGraph(AgentState)
graph.add_node("confirmation_node", confirmation)
graph.add_node("add_node", adder)
graph.add_node("sub_node", subtractor)
graph.add_node("router", lambda state: state)

graph.add_edge(START, "confirmation_node")
graph.add_edge("confirmation_node", "router")

graph.add_conditional_edges(
    "router",
    decide_next_node,
    {
        "add_operation": "add_node",
        "sub_operation": "sub_node"
    }
)

graph.add_edge("add_node", END)
graph.add_edge("sub_node", END)

app = graph.compile()

# Output a png of the graph
output_file = "graph.png"
graph_img = app.get_graph()

try:
    png_data = graph_img.draw_mermaid_png()

    with open(output_file, "wb") as f:
        f.write(png_data)
    print(f"✅ Graph successfully saved to {os.path.abspath(output_file)}")

except Exception as e:
    print(f"⚠️ Error saving graph using draw_mermaid_png: {e}")
    print("Please ensure 'langgraph-prebuilt' is correctly installed.")

initial_state_1 = AgentState(number1=10, operation="+", number2=5)
print(app.invoke(initial_state_1))
