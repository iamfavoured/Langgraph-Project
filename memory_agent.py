from typing import TypedDict, List,Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM
llm = OllamaLLM(model="gemma3:1b")

load_dotenv()

class AgentState(TypedDict):
    # messages: List[HumanMessage]
    # messages_2: List[AIMessage]
    messages: List[Union[HumanMessage,AIMessage]]


def process(state:AgentState) -> AgentState:
    """This node will solve the request you input"""

    response  = llm.invoke(state["messages"])

    state["messages"].append(AIMessage(content=response))
    print(f"\nAI: {response}")

    print("CURRENT_STATE:", state["messages"])
    return state


graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START,"process")
graph.add_edge("process", END)
agent = graph.compile()


conversation_history = []

user_input = input("Enter: ")

while user_input != "exit":

    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"messages": conversation_history})
    print(result["messages"])
    conversation_history = result["messages"]
    user_input = input("Enter: ")


with open("logging.txt","w") as file:
    file.write("Your coversation Log: \n")

    for message in conversation_history:
        if isinstance(message, HumanMessage):
            file.write(f"You: {message.content}\n")
        elif isinstance(message, AIMessage):
            file.write(f"AI: {message.content}\n\n")
    file.write("End of conversation")

print("Conversation saved to logging.txt")