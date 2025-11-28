from typing import TypedDict, List
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM
from langchain_core.messages import AIMessage

load_dotenv()


class AgentState(TypedDict):
    messages: List[HumanMessage]

llm = OllamaLLM(model="gemma3:1b")

def process(state: AgentState) -> AgentState:
    response = llm.invoke(state["messages"])
    print(f"\nAI: {response}")

    state["messages"].append(AIMessage(content=response))

    return state


graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START,"process")
graph.add_edge("process", END)
agent = graph.compile()

user_input = input("Enter: ")
# agent.invoke({"messages": [HumanMessage(content=user_input)]})

while user_input != "exit":
    agent.invoke({"messages": [HumanMessage(content=user_input)]})
    user_input = input("Enter:  ")


from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph

graph = StateGraph(AgentState)
graph.add_node