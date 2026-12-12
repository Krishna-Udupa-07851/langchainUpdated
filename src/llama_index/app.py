from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)

from llama_index.core import Document, VectorStoreIndex

# documents = [
#     Document(text="You can get a full refund within 30 days of delivery.", metadata={"file_name": "refunds.md"}),
#     Document(text="Standard delivery takes 3 to 5 working days.", metadata={"file_name": "delivery.md"}),
#     Document(text="The LMP-204 desk lamp has a known cable fault.", metadata={"file_name": "lamps.md"}),
#     Document(text="There is no fixed opening hours for the shop. It might keep waring", metadata={"file_name": "open.md"})
# ]
# index = VectorStoreIndex.from_documents(documents)

# retriever = index.as_retriever(similarity_top_k=3)
# for question in ["How do I get my money back?", "My parcel is late", "LMP-204", "When does the store open?"]:
#     results = retriever.retrieve(question)
#     print(question, [(r.metadata["file_name"], round(r.score, 3)) for r in results])

import os
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

def only_name(path):
    return {
        "file_name": os.path.basename(path),
        "folder": os.path.basename(os.path.dirname(path))
        }

folders = SimpleDirectoryReader("src/llama_index/help", file_metadata=only_name, required_exts=[".md"]).load_data()
nodes = SentenceSplitter(chunk_size=80, chunk_overlap=0).get_nodes_from_documents(folders)

index = VectorStoreIndex.from_documents(nodes)

# retriever = index.as_retriever(similarity_top_k=3)

# results = retriever.retrieve("When will my express order arrive?")
# for result in results:
#     snippet = " ".join(result.get_content().split())[:60]
#     print(f"{result.score:.3f}", result.metadata["file_name"], "|", snippet)