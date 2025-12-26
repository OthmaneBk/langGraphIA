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

class State(TypedDict):
    #Storing messages
    messages : Annotated[list, add_messages]

graph_builder = StateGraph(State)

#NODE 1
def chatbot(state : State):
    return {"messages":[llm.invoke(state["messages"])]}

graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START,"chatbot")
graph_builder.add_edge("chatbot",END)


graph = graph_builder.compile()


def run_chatbot():
    
    state = {"messages":[]}

    while True:
        user = input("You: ")
        if user.lower() in ["exit","quit"]:
            print("Exiting chat. Goodbye!")
            break
        
        state["messages"].append(
            {"role":"user","content":user}
        )
        state = graph.invoke(state)

        AIresponse = state["messages"][-1].content

        state["messages"].append({"role":"assistant","content":AIresponse})

        print("Bot:",AIresponse)
if __name__ == "__main__":
    run_chatbot()

"""user_input = input("Enter a message: ")

state = graph.invoke({"messages":[{
        "role":"user","content":user_input
}]})

print(state["messages"][-1].content)"""

"""from IPython.display import Image, display

def saveLangGraph(image_name:str):
    # Sauvegarde l'image du graphe
    try:
        mermaid_png = graph.get_graph().draw_mermaid_png()
        img = PILImage.open(io.BytesIO(mermaid_png))#mermaid_png est une séquence de Bytes, io.BytesIO permet de creer un objet qui se comporte comme une image qui sera exploitable afin de la save a partir de bytes
        img.save(image_name+".png")  # Sauvegarde dans un fichier
        print("L'image du graphe a été sauvegardée sous 'graph_visualization.png'.")
    except Exception as e:
        print(f"Impossible de sauvegarder l'image du graphe : {e}")

saveLangGraph(image_name="Basic_langGraph")"""