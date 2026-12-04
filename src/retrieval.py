from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from search import search_policies
from dotenv import load_dotenv
load_dotenv()

agent = create_agent(init_chat_model("groq:openai/gpt-oss-120b", temperature=0),  # uses your GROQ_API_KEY
                     tools=[search_policies],
                     system_prompt="Answer in one or two short sentences of plain text, using only what the search_policies tool returned. Name the source file in square brackets, like [refunds.md]. If the tool finds nothing, say the policies do not cover it.")

for question in ["How long does a refund take?", "Can I pay with bitcoin?", "Is express shipping free?"]:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].text, end="\n\n")