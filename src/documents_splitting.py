from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from policies import POLICIES

docs = [Document(page_content=text, metadata={"source": name}) for name, text in POLICIES.items()]

splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=0, add_start_index=True)
chunks = splitter.split_documents(docs)