from langgraph.graph import END, START, StateGraph

from .llm import get_llm
from .state import AgentState


def call_model(state: AgentState) -> dict:
    response = get_llm().invoke(state["messages"])
    return {"messages": [response]}


def build_graph(checkpointer):
    g = StateGraph(AgentState)
    g.add_node("call_model", call_model)
    g.add_edge(START, "call_model")
    g.add_edge("call_model", END)
    return g.compile(checkpointer=checkpointer)
