import re
import zlib
from langchain_core.embeddings import Embeddings

# words that appear everywhere and would make every text look alike
COMMON = {"a", "an", "and", "are", "can", "do", "does", "for", "how", "i",
          "if", "is", "it", "my", "of", "on", "the", "to", "what", "with", "your"}


class WordEmbeddings(Embeddings):
    def embed_query(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            if word not in COMMON:                                       # skip common words
                vector[zlib.crc32(word.rstrip("s").encode()) % 256] += 1.0  # hash into a slot
        return vector

    def embed_documents(self, texts):                                    # one vector per document
        return [self.embed_query(text) for text in texts]

if "__name__" == "__main__":
    model = WordEmbeddings()
    for text in ["refund", "Refunds", "shipping"]:
        vector = model.embed_query(text)
        print(f"{text:<9} slots {[i for i, v in enumerate(vector) if v]}")