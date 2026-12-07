from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from documents_splitting import chunks
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

store = Chroma(collection_name="policies",
               embedding_function=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
               persist_directory="./policy_store",
               collection_metadata={"hnsw:space": "cosine"}) # score as cosine, higher is closer

store.add_documents(chunks)
for question in ["How long does a refund take?", "Do you sell gift cards?"]:
    found = [doc for doc, score in store.similarity_search_with_relevance_scores(question, k=2) if score >= 0.7]
    print(question, "->", [doc.metadata["source"] for doc in found] or "No policy covers this.")

@tool
def search_policies(query: str) -> str:
    """Search the shop's policies on refunds, shipping and accounts.
    Pass the customer's question, word for word, as the query."""
    found = [doc for doc, score in store.similarity_search_with_relevance_scores(query, k=2) if score >= 0.3]
    if not found:
        return "No policy covers this."
    return "\n".join(f"[{doc.metadata['source']}] {doc.page_content}" for doc in found)