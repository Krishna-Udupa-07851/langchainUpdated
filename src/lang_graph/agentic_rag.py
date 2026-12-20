from dotenv import load_dotenv
load_dotenv()

docs = [
    "Refunds are processed within 5 working days.",
    "Orders ship within 2 working days.",
]
STOP = {"how", "long", "for", "a", "the", "to", "do", "you", "is"}

def search(query, docs):
    terms = [w for w in query.lower().split() if w not in STOP]
    return [d for d in docs if any(t in d.lower() for t in terms)]

from typing_extensions import TypedDict

class RagState(TypedDict):
    question: str
    documents: list[str]
    answer: str
    needs_retrieval: bool

def decide(state):
    # the video's rule: these words mean the question needs the documents
    retrieval_keywords = ["what", "how", "explain", "describe", "tell me"]
    question = state["question"].lower()
    return {"needs_retrieval": any(k in question for k in retrieval_keywords)}

def retrieve(state):
    return {"documents": search(state["question"], docs)}

from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
model = init_chat_model("groq:openai/gpt-oss-120b", temperature=0)  # uses your GROQ_API_KEY

def generate(state):
    if not state["documents"]:
        return {"answer": "I do not have information on that."}   # nothing retrieved: refuse
    context = "\n".join(state["documents"])
    reply = model.invoke([
        SystemMessage("Answer in one short sentence, using only these documents:\n" + context),
        HumanMessage(state["question"]),
    ])
    return {"answer": reply.content}

from langgraph.graph import StateGraph, START, END

def should_retrieve(state):
    return "retrieve" if state["needs_retrieval"] else "generate"

b = StateGraph(RagState)
b.add_node("decide", decide)
b.add_node("retrieve", retrieve)
b.add_node("generate", generate)
b.add_edge(START, "decide")
b.add_conditional_edges("decide", should_retrieve, {"retrieve": "retrieve", "generate": "generate"})
b.add_edge("retrieve", "generate")
b.add_edge("generate", END)
app = b.compile()

for q in ["how long for a refund", "do you deliver to Mars", "tell me about ship times"]:
    result = app.invoke({"question": q, "documents": [], "answer": "", "needs_retrieval": False})
    print(q, "| retrieve:", result["needs_retrieval"], "| docs:", len(result["documents"]), result["documents"])
    print("  ", result["answer"])