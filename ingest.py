import hashlib
import json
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
MANIFEST = "manifest.json"
EMBED_MODEL = "models/gemini-embedding-001"
CONFIG = {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "embed_model": EMBED_MODEL}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest():
    if Path(MANIFEST).exists():
        return json.loads(Path(MANIFEST).read_text())
    return {"config": {}, "files": {}}


def save_manifest(manifest):
    Path(MANIFEST).write_text(json.dumps(manifest, indent=2))

current = {str(p): file_hash(p) for p in sorted(Path("data").glob("*.pdf"))}
manifest = load_manifest()

if manifest["config"] != CONFIG or not Path(DB_DIR).exists():
    print("Settings changed or no database found: full rebuild")
    if Path(DB_DIR).exists():
        shutil.rmtree(DB_DIR)
    manifest = {"config": CONFIG, "files": {}}
    save_manifest(manifest)

stored = manifest["files"]

new = [f for f in current if f not in stored]
changed = [f for f in current if f in stored and current[f] != stored[f]]
removed = [f for f in stored if f not in current]
print(f"new: {len(new)}, changed: {len(changed)}, removed: {len(removed)}")

embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

for f in removed + changed:
    ids = db.get(where={"source": f})["ids"]
    if ids:
        db.delete(ids=ids)
    print(f"Deleted {len(ids)} old chunks of {f}")
    if f in removed:
        del stored[f]
        save_manifest(manifest)

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
to_add = new + changed

for n, f in enumerate(to_add):
    chunks = splitter.split_documents(PyPDFLoader(f).load())
    for i in range(0, len(chunks), BATCH_SIZE):
        db.add_documents(chunks[i : i + BATCH_SIZE])
        print(f"{f}: stored chunks {i} to {min(i + BATCH_SIZE, len(chunks)) - 1}")
        more_work = i + BATCH_SIZE < len(chunks) or n < len(to_add) - 1
        if more_work:
            print(f"Waiting {PAUSE_SECONDS}s to respect the rate limit...")
            time.sleep(PAUSE_SECONDS)
    stored[f] = current[f]
    save_manifest(manifest)
    print(f"Added {len(chunks)} chunks from {f}")

print("Done:", db._collection.count(), "chunks in", DB_DIR)
