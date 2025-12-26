from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from PIL import Image as PILImage
import io

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key="*********************************************"
)

class MessageClassifier(BaseModel):
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description="Classify if the message requires an emotional (therapist) or logical response."
    )

class State(TypedDict):
    messages : Annotated[list, add_messages]
    message_type: str | None 


def classify_message(state : State):
    last_message = state["messages"][-1] 
    classifier_llm = llm.with_structured_output(MessageClassifier)

    result = classifier_llm.invoke(
        [
            {"role":"system",
             "content":"""
                Classify the user message as either: 
                - 'emotional': if it asks for emotional support, therapy, deals with feelings, or personal problems.
                - 'logical': if it asks for logical reasoning, analysis, or factual information.
                """
            },
            {"role":"user","content":last_message.content}
        ]
    )
    return {"message_type": result.message_type}

#route to appropriate agent based on classification response 
def router(state : State):
    message_type = state.get("message_type","logical")

    if message_type == "emotional":
        return {"next":"therapist"}
    else:
        return {"next":"logical"}

def therapist_agent(state : State):
    last_message = state["messages"][-1]
    messages =[
        {"role":"system",
         "content":"""You are a compassionate therapist. Focus on the emotional aspects of the user's message.
                        Show empathy, validate their feelings, and help them process their emotions.
                        Ask thoughtful questions to help them explore their feelings more deeply.
                        Avoid giving logical solutions unless explicitly asked."""},
        {"role":"user","content":last_message.content}
    ]
    reply = llm.invoke(messages)
    return {"messages":[{"role":"assistant","content":reply.content}]}

def logical_agent(state : State):
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """You are a purely logical assistant. Focus only on facts and information.
            Provide clear, concise answers based on logic and evidence.
            Do not address emotions or provide emotional support.
            Be direct and straightforward in your responses."""
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}


graph_builder = StateGraph(State)

graph_builder.add_node("classifer", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist_agent", therapist_agent)
graph_builder.add_node("logical_agent", logical_agent)

graph_builder.add_edge(START,"classifer")
graph_builder.add_edge("classifer","router")

graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {
        "therapist":"therapist_agent",
        "logical":"logical_agent"
    }
    )

graph_builder.add_edge("therapist_agent",END)
graph_builder.add_edge("logical_agent",END)

graph = graph_builder.compile()


def run_chatbot():
    state = {"messages":[],"message_typ":None}

    while True:
        user = input("You: ")
        if user.lower() in ["exit","quit"]:
            print("Exiting chat. Goodbye!")
            break
        state["messages"].append({"role":"user","content":user})
        state = graph.invoke(state)

        print("Bot:",state.get("messages")[-1].content)

if __name__ == "__main__":
    run_chatbot()