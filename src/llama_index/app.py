from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)

from llama_index.core import Document, VectorStoreIndex

documents = [
    Document(text="You can get a full refund within 30 days of delivery.", metadata={"file_name": "refunds.md"}),
    Document(text="Standard delivery takes 3 to 5 working days.", metadata={"file_name": "delivery.md"}),
    Document(text="The LMP-204 desk lamp has a known cable fault.", metadata={"file_name": "lamps.md"}),
    Document(text="There is no fixed opening hours for the shop. It might keep waring", metadata={"file_name": "open.md"})
]
index = VectorStoreIndex.from_documents(documents)

retriever = index.as_retriever(similarity_top_k=3)
for question in ["How do I get my money back?", "My parcel is late", "LMP-204", "When does the store open?"]:
    results = retriever.retrieve(question)
    print(question, [(r.metadata["file_name"], round(r.score, 3)) for r in results])