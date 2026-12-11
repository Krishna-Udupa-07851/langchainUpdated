import os

from llama_index.core import SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings

Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)

def only_name(path):
    return {
        "file_name": os.path.basename(path),
        "folder": os.path.basename(os.path.dirname(path))
        }


documents = SimpleDirectoryReader("src/llama_index/help", file_metadata=only_name, required_exts=[".md"]).load_data()

# from llama_index.core.node_parser import SentenceSplitter

# for size in (64, 128, 256):
#     nodes = SentenceSplitter(chunk_size=size, chunk_overlap=0).get_nodes_from_documents(documents)

#     print("size:", size, len(documents), "documents ->", len(nodes), "nodes")
#     for node in nodes:
#         print(node.metadata["file_name"], "|", node.get_content().replace("\n", " ")[:60])


from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore

pipeline = IngestionPipeline(
    transformations=[SentenceSplitter(chunk_size=80, chunk_overlap=0), Settings.embed_model],
    docstore=SimpleDocumentStore(),
)

first = pipeline.run(documents=documents)
print("first run:", len(first), "nodes, embedded:", first[0].embedding is not None)

second = pipeline.run(documents=documents)
print("second run:", len(second), "nodes")

with open("src/llama_index/help/delivery.md", "a") as f:
    f.write("\nOrders placed on a Sunday are sent on Monday.\n")

updated = SimpleDirectoryReader("src/llama_index/help", file_metadata=only_name, filename_as_id=True).load_data()
print("after an edit:", len(pipeline.run(documents=updated)), "nodes")
