import shutil
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 50
PAUSE_SECONDS = 60
DB_DIR = "chroma_db"

docs = []
for pdf in Path("data").glob("*.pdf"):
    docs.extend(PyPDFLoader(str(pdf)).load())
print(f"Loaded {len(docs)} pages")

if not docs:
    raise SystemExit("No PDFs found in data/. Add some and rerun.")

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

if Path(DB_DIR).exists():
    shutil.rmtree(DB_DIR)
    print("Removed old database")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

for i in range(0, len(chunks), BATCH_SIZE):
    db.add_documents(chunks[i : i + BATCH_SIZE])
    print(f"Stored chunks {i} to {min(i + BATCH_SIZE, len(chunks)) - 1}")
    if i + BATCH_SIZE < len(chunks):
        print(f"Waiting {PAUSE_SECONDS}s to respect the rate limit...")
        time.sleep(PAUSE_SECONDS)

print("Done:", db._collection.count(), "chunks saved to", DB_DIR)
