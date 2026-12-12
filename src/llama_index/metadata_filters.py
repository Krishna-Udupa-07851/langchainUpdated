from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
import os

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex


def with_audience(path):
    if "/staff/" in path.replace("\\", "/"):
        audience="staff"
    elif "/partner/" in path.replace("\\", "/"):
        audience="partner"
    else:
        audience = "customer"
    return {"file_name": os.path.basename(path), "audience": audience}


documents = SimpleDirectoryReader(".", recursive=True, required_exts=[".md"], file_metadata=with_audience).load_data()

for document in documents:
    document.excluded_embed_metadata_keys = ["audience"]
    document.excluded_llm_metadata_keys = ["audience"]
index = VectorStoreIndex.from_documents(documents)

retriever = index.as_retriever(similarity_top_k=2)
print("no filter: ", [n.metadata["file_name"] for n in retriever.retrieve("Who approves a large refund?")])

from llama_index.core.vector_stores import MetadataFilter, MetadataFilters, FilterOperator

customers_only = MetadataFilters(filters=[MetadataFilter(key="audience", value="customer", operator=FilterOperator.EQ)])
retriever = index.as_retriever(similarity_top_k=2, filters=customers_only)
print("customer:  ", [n.metadata["file_name"] for n in retriever.retrieve("Who approves a large refund?")])


staff_only = MetadataFilters(filters=[MetadataFilter(key="audience", value="staff", operator=FilterOperator.EQ)])
retriever = index.as_retriever(similarity_top_k=2, filters=staff_only)
print("Staff:  ", [n.metadata["file_name"] for n in retriever.retrieve("Who approves a large refund?")])


partner_only = MetadataFilters(filters=[MetadataFilter(key="audience", value="partner", operator=FilterOperator.EQ)])
retriever = index.as_retriever(similarity_top_k=2, filters=partner_only)
print("Partner:  ", [n.metadata["file_name"] for n in retriever.retrieve("Who approves a large refund?")])