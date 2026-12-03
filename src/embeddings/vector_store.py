from langchain_core.vectorstores import InMemoryVectorStore
from documents_splitting import chunks            # the chunks from the documents lesson
from embeddings.word_embedings import WordEmbeddings

store = InMemoryVectorStore(WordEmbeddings())   # embeds each chunk on add
store.add_documents(chunks)

for question in ["Is shipping free?", "How do I reset my password?"]:
    doc, score = store.similarity_search_with_score(question, k=2)[0]
    print(f"{score:.2f} {doc.metadata['source']:<12} {question}")