from dotenv import load_dotenv
load_dotenv()

import os

from google import genai
from openai import OpenAI

groq = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
reply = groq.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": "Reply with the single word: ready"}],
)
print(reply.choices[0].message.content)

gemini = genai.Client()
result = gemini.models.embed_content(model="gemini-embedding-2", contents=["TechNest return policy"])
print(len(result.embeddings[0].values), "numbers in one Gemini embedding")