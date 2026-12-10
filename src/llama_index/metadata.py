from llama_index.core import Document
from llama_index.core.schema import MetadataMode

doc = Document(text="Standard delivery takes 3 to 5 working days.", metadata={"file_name": "delivery.md", "reviewed_by": "ops-team", "product": "LMP-204"})
doc.excluded_embed_metadata_keys = ["reviewed_by"]

print(doc.get_content(metadata_mode=MetadataMode.EMBED))
print("---")
print(doc.get_content(metadata_mode=MetadataMode.LLM))
print("---")
print(doc.get_content(metadata_mode=MetadataMode.NONE))