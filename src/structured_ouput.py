from langchain.chat_models import init_chat_model
from constants import GROQ_MODEL
from dotenv import load_dotenv
load_dotenv()

model = init_chat_model(GROQ_MODEL)

from pydantic import BaseModel, Field

class Actor(BaseModel):
    name: str
    role: str

class MovieDetails(BaseModel):
    title: str
    year: int
    cast: list[Actor]
    genres: list[str]
    budget: float | None = Field(None, description="Budget in millions USD")

model_with_structure = model.with_structured_output(MovieDetails, method="json_schema")

response = model_with_structure.invoke("Provide details about the movie Inception")
print(response)