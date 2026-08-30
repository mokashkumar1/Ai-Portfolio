import os 
from pathlib import Path
from dotenv import load_dotenv
from groq import groq
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = groq.Client(api_key=my_api_key)
model = "openai/gpt-oss-120b"
