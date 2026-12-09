import os

from llama_index.core import SimpleDirectoryReader


def only_name(path):
    return {
        "file_name": os.path.basename(path),
        "folder": os.path.basename(os.path.dirname(path))
        }


documents = SimpleDirectoryReader("src/llama_index/help", file_metadata=only_name, required_exts=[".md"]).load_data()

from llama_index.core.node_parser import SentenceSplitter

for size in (64, 128, 256):
    nodes = SentenceSplitter(chunk_size=size, chunk_overlap=0).get_nodes_from_documents(documents)

    print("size:", size, len(documents), "documents ->", len(nodes), "nodes")
    for node in nodes:
        print(node.metadata["file_name"], "|", node.get_content().replace("\n", " ")[:60])