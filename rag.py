from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_API_KEY, LLM_MODEL, MIN_SCORE, SYSTEM_PROMPT, TOP_K

llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0, api_key=GEMINI_API_KEY)


def retrieve(db, question: str):
    results = db.similarity_search_with_relevance_scores(question, k=TOP_K)
    return [(doc, score) for doc, score in results if score >= MIN_SCORE]


def ask(db, question: str):
    hits = retrieve(db, question)
    if not hits:
        return "No relevant information found in the document.", []

    context = "\n\n---\n\n".join(
        f"[Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
        for doc, _ in hits
    )
    response = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {question}"),
    ])
    sources = [
        {
            "page": doc.metadata.get("page", 0) + 1,
            "score": round(score, 3),
            "text": doc.page_content,
        }
        for doc, score in hits
    ]
    return response.text, sources
