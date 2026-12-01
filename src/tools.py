from langchain.tools import tool

ORDERS = {"A17": "shipped on 3 March", "C40": "waiting for stock"}


@tool("order_status", description="order's shipping status by its id, such as A17.")
def lookup_order(order_id: str) -> str:
    # """Look up an order's shipping status by its id, such as A17."""
    status = ORDERS.get(order_id)
    return f"{order_id} {status}." if status else f"{order_id} is not an order we have."

# print(lookup_order.name)
# print(lookup_order.description)
# print(lookup_order.args)

# print(lookup_order.invoke({"order_id": "A17"}))
# print(lookup_order.invoke({"order_id": "B22"}))

from langchain.messages import HumanMessage, SystemMessage
from langchain.chat_models import init_chat_model
from constants import GROQ_MODEL
from dotenv import load_dotenv
load_dotenv()

model = init_chat_model(GROQ_MODEL, temperature=0).bind_tools([lookup_order])  # uses your GROQ_API_KEY
system = SystemMessage("You are the support assistant for a small online shop. Answer in one or two short sentences, using only what the tools returned.")
question = HumanMessage("Where is my order A17?")

request = model.invoke([system, question])
print(repr(request.text))    # the reply's text
print(request.tool_calls)

call = request.tool_calls[0]
result = lookup_order.invoke(call)
print(f'######## Result', result)
print(type(result))
print(type(result).__name__, result.text)
print("######################", result.tool_call_id, call["id"])

answer = model.invoke([system, question, request, result])
print(f"########### Answer: ",answer)
print(answer.text)