from llama_index.core.llms import MockLLM
from app import nodes, index
from llama_index.core import Settings

Settings.llm = MockLLM()
query_engine = index.as_query_engine(similarity_top_k=1)
print(query_engine.query("How long does standard delivery take?"))