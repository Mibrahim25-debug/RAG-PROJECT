import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

PDF_FILE_PATH = "retail_logistics.pdf"
FAISS_DB_PATH = "faiss_index"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200