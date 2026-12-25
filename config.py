import os

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

TOP_K = 4
MIN_SCORE = 0.35

EMBED_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "Answer using the provided context. You may summarize and draw "
    "reasonable conclusions from it, such as suggesting suitable roles "
    "from the skills and experience listed, but do not add facts that "
    "are not in the context. If the context does not contain what is "
    "needed, say \"I don't know based on the document.\""
)
