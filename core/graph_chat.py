from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage
from core.chains import build_qa_chain

class ChatState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    question: str
    history_text: str
    answer: str

qa_chain = build_qa_chain()

def rag_node(state: ChatState):
    q = state["question"]
    hist = state["history_text"]
    ans = qa_chain.invoke({"question": q, "history": hist})
    return {"answer": ans}

def build_chat_graph():
    builder = StateGraph(ChatState)
    builder.add_node("rag_infer", rag_node)
    builder.add_edge(START, "rag_infer")
    builder.add_edge("rag_infer", END)
    graph = builder.compile()
    return graph
