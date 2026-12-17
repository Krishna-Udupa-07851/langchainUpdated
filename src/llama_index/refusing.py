from llama_index.core.postprocessor import SimilarityPostprocessor
from extractive_llm import ExtractiveLLM
from app import index

for cutoff in (0.1, 0.5):
    query_engine = index.as_query_engine(
        llm=ExtractiveLLM(),
        similarity_top_k=2,
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=cutoff)],
    )
    for question in ["How long does standard delivery take?", "What are your opening hours?", "Can I return a used bulb?"]:
        response = query_engine.query(question)
        print(question, "->", f"{response} ({len(response.source_nodes)} sources)" if response.source_nodes else "I can't answer the question since there are no relevant documents.")