from llama_index.retrievers.bm25 import BM25Retriever
from app import nodes, index

keyword = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=4)
semantic = index.as_retriever(similarity_top_k=2)

for question in ["LMP-204", "cable fault on my lamp", "Is reimbursement possible?", "2pm", "parcel late"]:
    print(question)
    print("   keyword: ", [(n.metadata["file_name"], round(n.score, 2)) for n in keyword.retrieve(question)])
    print("   semantic:", [(n.metadata["file_name"], round(n.score, 2)) for n in semantic.retrieve(question)])