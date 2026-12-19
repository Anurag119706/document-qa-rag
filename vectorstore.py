import hashlib

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import EMBED_MODEL, GEMINI_API_KEY

embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, api_key=GEMINI_API_KEY)


def build_index(chunks):
    seen, unique = set(), []
    for c in chunks:
        key = hashlib.md5(
            f"{c.metadata.get('source')}-{c.metadata.get('page')}-{c.page_content}".encode()
        ).hexdigest()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return FAISS.from_documents(unique, embeddings)
