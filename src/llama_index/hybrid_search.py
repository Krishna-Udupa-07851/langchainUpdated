from llama_index.retrievers.bm25 import BM25Retriever
from app import nodes, index

keyword = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=4)
semantic = index.as_retriever(similarity_top_k=2)


from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever

hybrid = QueryFusionRetriever(
    [keyword, semantic],
    llm=MockLLM(),
    similarity_top_k=2,
    num_queries=1,
    mode="reciprocal_rerank",
    use_async=False,
)
for question in ["LMP-204", "Is reimbursement possible?", "Is the LMP-204 refundable?"]:
    print(question, [(n.metadata["file_name"], round(n.score, 4)) for n in hybrid.retrieve(question)])