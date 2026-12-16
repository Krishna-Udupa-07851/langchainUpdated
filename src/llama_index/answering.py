from extractive_llm import ExtractiveLLM
from app import index
from llama_index.core import Settings

Settings.llm = ExtractiveLLM()

query_engine = index.as_query_engine(similarity_top_k=2)
for question in ["How long until my refund money reaches my card?", "Is the LMP-204 lamp safe?", "What are your opening hours?"]:
    response = query_engine.query(question)
    if str(response) == "I could not find that in the documents.":
        print(response)
        continue
    sources = sorted({(node.metadata["file_name"], node.score) for node in response.source_nodes})
    print(f"{response} [{sources}]")