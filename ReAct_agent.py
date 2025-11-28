# from typing import TypedDict, List,Union, Annotated,Sequence

# ## base message: the foundation class for all messages types in langgraph
# ## Tool_msg: passes data back to llm after it calls a tool such as the content and the tool call id 
# ## Sys msg: msg for providing instructions to llm
# from langchain_core.messages import BaseMessage, ToolMessage,SystemMessage
# from langchain_core.tools import tool
# from langgraph.graph.message import add_messages  #reducer function-- tells us how to merge new data into the current state-- aggregates data in the state
# from langgraph.prebuilt import ToolNode
# from langgraph.graph import StateGraph, START, END
# from dotenv import load_dotenv
# from langchain_ollama import OllamaLLM
# from langchain_ollama import ChatOllama
# from langchain_core.messages import HumanMessage





# ### Create a robust ReAct Agent----reasoning and actiing
# load_dotenv()


# ##Annotated - provides additional context without affecting the data type

# # email = Annotated[str,"This has to be a valid email format"]
# # print(email.__metadata__)

# ## Sequence-  To automatically handle the state updates


# class AgentState(TypedDict):
#     messages:  Annotated[Sequence[BaseMessage], add_messages]


# @tool
# def add(a: int, b:int):
#     """This is an addition function that adds 2 numbers"""

#     return a+b

# tools = [add]

# model = ChatOllama(model="gemma3:1b").bind_tools(tools)

# # def model_call(state:AgentState) -> AgentState:
    
# #     system_prompt = SystemMessage(

# #         content="You are my AI assistent, please answer the questions to the bets of your ability"
# #     )

# #     response = model.invoke([system_prompt]) + list(state["messages"])
# #     return {"messages":[response]}

# from langchain_core.messages import AIMessage

# # def model_call(state: AgentState) -> AgentState:
# #     system_prompt = SystemMessage(content="You are my AI assistant. Please answer the questions clearly.")
# #     messages = [system_prompt] + list(state["messages"])

# #     response = model.invoke(messages)

# #     # ✅ Ensure the response is a proper AIMessage
# #     if isinstance(response, str):
# #         response = AIMessage(content=response)
# #     elif not isinstance(response, BaseMessage):
# #         response = AIMessage(content=str(response))

# #     return {"messages": state["messages"] + [response]}


# # Keep it as a function
# model_func = ChatOllama(model="llama3.1:8b").bind_tools(tools)

# def model_call(state: AgentState) -> AgentState:
#     system_prompt = SystemMessage(content="You are an AI assistant that can use tools when needed.")
#     messages = [system_prompt] + list(state["messages"])

#     # Use .run() with RunnableBinding
#     response = model_func.run(messages)

#     # Wrap into AIMessage if needed
#     if isinstance(response, str):
#         response = AIMessage(content=response)
#     elif not isinstance(response, BaseMessage):
#         response = AIMessage(content=str(response))

#     return {"messages": state["messages"] + [response]}



#     # # Combine the system prompt and the user's messages
#     # messages = [system_prompt] + list(state["messages"])

#     # # Call the model with the full context
#     # response = model.invoke(messages)

#     # # Return the new AI message added to state
#     # return {"messages": state["messages"] + [response]}


# def should_continue(state: AgentState):

#     messages =state["messages"]
#     last_message = messages[-1]
#     if not last_message.tool_calls:
#         return "end"
#     else:
#         return "continue"

# graph = StateGraph(AgentState)
# graph.add_node("our_agent", model_call)

# tool_node =ToolNode(tools=tools)
# graph.add_node("tools", tool_node)

# graph.set_entry_point("our_agent")

# graph.add_conditional_edges(

#     "our_agent",
#     should_continue,
#     {
#         "continue":"tools",
#         "end":END
#     }
# )

# graph.add_edge("tools","our_agent")
# app = graph.compile()


# def print_stream(stream):
#     for s in stream:
#         message = s["messages"][-1]
#         if isinstance(message, tuple):
#             print(message)
#         else:
#             message.pretty_print()


# # inputs = {"messages": [("user", "Add 3+4.")]}

# inputs = {"messages": [HumanMessage(content="Add 3 + 4.")]}
# print_stream(app.stream(inputs, stream_mode="values"))

from typing import TypedDict, Sequence, Annotated
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

# -------------------------------
# Define Agent State
# -------------------------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# -------------------------------
# Define Tools
# -------------------------------
@tool
def add(a: int, b: int):
    """Add two numbers."""
    return a + b


@tool
def subtract(a: int, b: int):
    """Subtract fn"""
    return a - b

@tool
def multply(a: int, b: int):
    """multiply func"""
    return a * b

tools = [add, subtract, multply]

# -------------------------------
# Initialize the model (unbound)
# -------------------------------
model = ChatOllama(model="gemma3:1b")  # gemma3 works reliably without tool binding

# -------------------------------
# Model call node
# -------------------------------
def model_call(state: AgentState) -> AgentState:
    # system_prompt = SystemMessage(
    #     content="You are an AI assistant. Use the tools if necessary via the ToolNode."
    # )
    system_prompt = SystemMessage(
        content=(
            "You are an AI assistant. "
            "Do NOT calculate numbers internally or provide code. "
            "Always use the available tools for arithmetic operations. "
            "Generate a tool call using the tool name and arguments for any math."
        )
    )


    messages = [system_prompt] + list(state["messages"])

    # Call the model normally
    response = model.invoke(messages)

    # Wrap in AIMessage if necessary
    if isinstance(response, str):
        response = AIMessage(content=response)
    elif not isinstance(response, BaseMessage):
        response = AIMessage(content=str(response))

    return {"messages": state["messages"] + [response]}

# -------------------------------
# Conditional: decide whether to continue
# -------------------------------
def should_continue(state: AgentState):
    last = state["messages"][-1]
    # Continue if last message includes tool calls
    return "continue" if getattr(last, "tool_calls", None) else "end"

# -------------------------------
# Build the LangGraph
# -------------------------------
graph = StateGraph(AgentState)

# Add nodes
graph.add_node("our_agent", model_call)
graph.add_node("tools", ToolNode(tools=tools))

# Entry point
graph.set_entry_point("our_agent")

# Conditional edges
graph.add_conditional_edges("our_agent", should_continue, {"continue": "tools", "end": END})
graph.add_edge("tools", "our_agent")

# Compile graph
app = graph.compile()

# -------------------------------
# Streaming helper
# -------------------------------
def print_stream(stream):
    for s in stream:
        s["messages"][-1].pretty_print()

# -------------------------------
# Run example
# -------------------------------
inputs = {"messages": [HumanMessage(content="7*433")]}
print_stream(app.stream(inputs, stream_mode="values"))
