from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

load_dotenv()

MAX_DISTANCE = 0.75
REFUSAL = "I don't know based on these documents."

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=6)
prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
If the context doesn't contain the answer, say "I don't know based on these documents."

Context:
{context}

Question: {question}"""
)

chain = prompt | model | StrOutputParser()

rewrite_prompt = ChatPromptTemplate.from_template(
    """Given the chat history and a follow-up question, rewrite the follow-up
as a standalone question that makes sense without the history.
If it is already standalone, return it unchanged. Return only the question.

Chat history:
{history}

Follow-up question: {question}"""
)
rewrite_chain = rewrite_prompt | model | StrOutputParser()

USE_HYBRID = False

_data = db.get()
all_chunks = [Document(page_content=t, metadata=m) for t, m in zip(_data["documents"], _data["metadatas"])]


def tokenize(text):
    return re.findall(r"\d+(?:\.\d+)?|\w+", text.lower())


bm25 = BM25Okapi([tokenize(c.page_content) for c in all_chunks])


def bm25_search(query, k=10):
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(all_chunks)), key=lambda i: scores[i], reverse=True)[:k]
    return [all_chunks[i] for i in top if scores[i] > 0]


def rrf(result_lists, k=60):
    scores, docs = {}, {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            docs[doc.page_content] = doc
            scores[doc.page_content] = scores.get(doc.page_content, 0) + 1 / (k + rank + 1)
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]


def format_history(history):
    return "\n".join(f"User: {q}\nAssistant: {a[:300]}" for q, a in history[-3:])

def ask(question, history=None):
    standalone = question
    if history:
        standalone = rewrite_chain.invoke(
            {"history": format_history(history), "question": question}
        ).strip()

    vec_results = db.similarity_search_with_score(standalone, k=10)
    best_distance = vec_results[0][1]
    vec_hits = [doc for doc, score in vec_results if score <= MAX_DISTANCE]

    if not vec_hits:
        return {"answer": REFUSAL, "sources": [], "best_distance": best_distance, "standalone": standalone}

    if USE_HYBRID:
        hits = rrf([vec_hits, bm25_search(standalone, k=10)])[:4]
    else:
        hits = vec_hits[:4]

    context = "\n\n".join(h.page_content for h in hits)
    answer = chain.invoke({"context": context, "question": standalone})

    normalised = answer.strip().lower().replace("\u2019", "'")
    if normalised.startswith("i don't know"):
        sources = []
    else:
        sources = sorted({(h.metadata["source"], h.metadata["page"] + 1) for h in hits})

    return {"answer": answer, "sources": sources, "best_distance": best_distance, "standalone": standalone}