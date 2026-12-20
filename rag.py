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

def ask(question):
    results = db.similarity_search_with_score(question, k=4)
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