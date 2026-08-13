import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai

app = FastAPI()

# Allow your GitHub Pages website to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini API key
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

# IMPORTANT:
# Replace this with the File Search store name
# that your upload_pdf.py printed.
STORE_NAME = "fileSearchStores/connex-pdf-knowledge-3lkyyc9ene91"


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return {"status": "Connex AI is running"}


@app.post("/ask")
def ask_question(data: Question):

    prompt = f"""
You are Connex, a helpful AI assistant.

Answer the user's question using ONLY information
found in the provided PDF documents.

Rules:
- Answer the exact question asked.
- Stay relevant.
- Do not provide unrelated information.
- Do not invent facts.
- Keep answers concise and easy to understand.
- Normally use 2-5 sentences.
- Use bullet points when useful.
- If the PDFs do not contain the answer, say:
  "I couldn't find that information in the provided documents."

User question:
{data.question}
"""

    interaction = client.interactions.create(
        model="gemini-3.6-flash",
        input=prompt,
        tools=[
            {
                "type": "file_search",
                "file_search_store_names": [STORE_NAME]
            }
        ]
    )

    answer = ""

    for step in interaction.steps:
        if step.type == "model_output":
            for content in step.content:
                if content.type == "text":
                    answer += content.text

    return {
        "answer": answer
    }