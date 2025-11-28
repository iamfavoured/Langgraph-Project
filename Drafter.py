from typing import TypedDict, Sequence, Annotated
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage,ToolMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from dotenv import load_dotenv



## This is the global varaiable to store the document content

document_content = ""

class AgentState(TypedDict):
    messages:  Annotated[Sequence[BaseMessage], add_messages]


@tool
def update(content: str) -> str:
    """Updates the document with the provided content"""

    global document_content
    document_content = content
    return f"Document has been successfully updated! The current content is: \n {document_content}"

@tool
def save(filename:str) -> str:
    """Save the current document to a text file and finish the process
    
        Args:
        filename:Name for the text file
    """
    global document_content

    if not filename.endswith('.txt'):
        filename = f"{filename}.txt"

    try:
        with open(filename, 'w') as file:
            file.write(document_content)
        print(f"\n Document has been saved to file_name {filename}")
        return f"Document has ben saved successfully to {filename}"
    
    except Exception as e:
        return f"Error saving document: {str(e)}"
    

tools= [update, save]

model = ChatOllama(model="gemma3:1b")


# def our_agent(state:AgentState) -> AgentState:
#     system_prompt = SystemMessage(content=f"""

#         You are a Drafter, a helpful writing assistant. You are going to help the user update and modify documents.
                                  
#     - if the user wants to update or modify content, use the 'update' tool with the complete updated content.
#     - If the user wants to save and finnish, you need to use the 'save tool.
#     - Make sure to always show the current document state after modificationsand also what tools are being used
                                  
#     The current document content is:{document_content}
#     """
#     )

#     if not state["messages"]:
#         user_input = "I'm ready to help you update a documen. What would you like to create"
#         user_message = HumanMessage(content=user_input)

#     else:
#         user_input = input("\n what would you like to do with the document? ")
#         print(f"\n USER: {user_input}")
#         user_message = HumanMessage(content=user_input)

#     all_messages = [system_prompt] + list(state["messages"]) + [user_message]

#     response  = model.invoke(all_messages)

#     print(f"\n AI: {response.content}")
#     if hasattr(response,"tools_calls") and response.tool_calls:
#         print(f" USING TOOLS: {[tc['name'] for tc in response.tool_calls]}")

#     return {"messages": list(state["messages"]) +[user_message, response]}

def our_agent(state:AgentState) -> AgentState:
    global document_content

    system_prompt = SystemMessage(content=f"""
        You are a Drafter, a helpful writing assistant.
        Current document content: {document_content}
    """)

    # Get user input
    if not state["messages"]:
        user_input = "I'm ready to help you update a document. What would you like to create?"
    else:
        user_input = input("\n what would you like to do with the document? ")
    user_message = HumanMessage(content=user_input)

    # Build message history
    all_messages = [system_prompt] + list(state["messages"]) + [user_message]

    # Get AI response
    response = model.invoke(all_messages,tools = tools)
    print(f"\n AI: {response.content}")

    # Detect if AI wants to call a tool
    tool_msgs = []
    if "save" in user_input.lower():
        # Directly call save tool via ToolMessage
        return {"messages": list(state["messages"]) + [user_message, response]}

    elif "update" in user_input.lower():
        tool_msgs.append(ToolMessage(content="update", tool_name="update", tool_input=response.content))

    return {"messages": list(state["messages"]) + [user_message, response] + tool_msgs}



def should_continue(state:AgentState) -> str:
    """Determine if we should continue or end the conversation"""

    messages = state["messages"]

    if not messages:
        return "continue"
    
    # This looks for the most recent tool message ...
    for message in reversed(messages):
        #... and checks if this is a ToolMessage resulting from save
        if (isinstance(message, ToolMessage) and 
            "saved" in message.content.lower() and 
            "document" in message.content.lower()):
            return "end" # goes to the end edge which leads to endpoint
        
    return "continue"


def print_messages(messages):
    """Function I made to print the messages in a more readable format"""

    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n TOOL RESULT: {message.content}")


graph = StateGraph(AgentState)
graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")

graph.add_edge("agent", "tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue":"agent",
        "end": END
    }
)

app = graph.compile()

def run_document_agent():
    print("\n ====DRAFTER ===")

    state = {"messages": []}

    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step["messages"])

    print("\n =====DRAFTER FINISHED ====")


if __name__ == "__main__":
    run_document_agent()



#     from langgraph_core import Node, Graph, AgentState

# # Node that produces data
# class Producer(Node):
#     def process(self, state: AgentState) -> AgentState:
#         state["shared_data"] = {"value": 42}
#         return state

# # Node that consumes data from another node
# class Consumer(Node):
#     def process(self, state: AgentState) -> AgentState:
#         data = state.get("shared_data", {})
#         print(f"Injected value: {data.get('value')}")
#         return state

# graph = Graph()
# graph.add_node("producer", Producer())
# graph.add_node("consumer", Consumer())

# # Injector collaboration: Consumer automatically accesses Producer's data
# graph.connect("producer", "consumer")

# state = AgentState()
# graph.run(state)





## -------------------------

from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

# Global document variable
document_content = ""


# -------------------------------
# 1️⃣ Define your AgentState
# -------------------------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# -------------------------------
# 2️⃣ Define tools
# -------------------------------
@tool
def update(content: str) -> str:
    """Updates the document with the provided content"""
    global document_content
    document_content = content
    return f"✅ Document updated! Current content:\n{document_content}"


@tool
def save(filename: str) -> str:
    """Save the document to a text file"""
    global document_content
    if not filename.endswith(".txt"):
        filename += ".txt"

    try:
        with open(filename, "w") as f:
            f.write(document_content)
        return f"💾 Document saved successfully to {filename}"
    except Exception as e:
        return f"❌ Error saving document: {str(e)}"


tools = [update, save]


# -------------------------------
# 3️⃣ LLM setup (with tools)
# -------------------------------
model = ChatOllama(model="gemma3:1b").bind_tools(tools)


# -------------------------------
# 4️⃣ Agent node
# -------------------------------
def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(
        content=f"""
You are a helpful writing assistant (Drafter).
- If the user wants to edit or rewrite, use the `update` tool with full content.
- If they want to save or finish, use the `save` tool.
Current document: {document_content}
"""
    )

    # Ask the user
    user_input = input("\n🧑 USER: What would you like to do? ")
    user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + list(state["messages"]) + [user_message]

    # AI response (it will decide if it wants to call a tool)
    response = model.invoke(all_messages)

    print(f"\n🤖 AI: {response.content}")

    return {"messages": list(state["messages"]) + [user_message, response]}


# -------------------------------
# 5️⃣ Continue or End?
# -------------------------------
def should_continue(state: AgentState) -> str:
    messages = state["messages"]
    for msg in reversed(messages):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                if tool_call["name"] == "save":
                    return "end"
    return "continue"


# -------------------------------
# 6️⃣ Graph setup
# -------------------------------
graph = StateGraph(AgentState)
graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")
graph.add_edge("agent", "tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue": "agent",
        "end": END,
    },
)

app = graph.compile()


# -------------------------------
# 7️⃣ Run the agent
# -------------------------------
def run_document_agent():
    print("\n===== 📝 DRAFTER STARTED =====")
    state = {"messages": []}
    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            for msg in step["messages"]:
                if msg.__class__.__name__ == "ToolMessage":
                    print(f"\n🛠️ TOOL RESULT: {msg.content}")
    print("\n===== ✅ DRAFTER FINISHED =====")


if __name__ == "__main__":
    run_document_agent()
