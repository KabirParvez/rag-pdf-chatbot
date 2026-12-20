from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

MAX_DISTANCE = 0.75
REFUSAL = "I don't know based on these documents."

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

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


def format_history(history):
    return "\n".join(f"User: {q}\nAssistant: {a[:300]}" for q, a in history[-3:])

def ask(question, history=None):
    standalone = question
    if history:
        standalone = rewrite_chain.invoke(
            {"history": format_history(history), "question": question}
        ).strip()

    results = db.similarity_search_with_score(standalone, k=4)
    best_distance = results[0][1]
    hits = [doc for doc, score in results if score <= MAX_DISTANCE]

    if not hits:
        return {"answer": REFUSAL, "sources": [], "best_distance": best_distance}

    context = "\n\n".join(h.page_content for h in hits)
    answer = chain.invoke({"context": context, "question": question})

    normalised = answer.strip().lower().replace("’", "'")
    if normalised.startswith("i don't know"):
        sources = []
    else:
        sources = sorted({(h.metadata["source"], h.metadata["page"] + 1) for h in hits})

    return {"answer": answer, "sources": sources, "best_distance": best_distance}