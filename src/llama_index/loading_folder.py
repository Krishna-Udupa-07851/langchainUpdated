import os

from llama_index.core import SimpleDirectoryReader


def only_name(path):
    return {
        "file_name": os.path.basename(path),
        "folder": os.path.basename(os.path.dirname(path))
        }


documents = SimpleDirectoryReader("src/llama_index/help", file_metadata=only_name, required_exts=[".md"]).load_data()

print(len(documents))
for document in documents:
    print(document.metadata, document.text[:80])