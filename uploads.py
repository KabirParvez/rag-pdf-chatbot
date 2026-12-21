import tempfile
import uuid

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import embeddings

MAX_PAGES = 30
MAX_CHUNKS = 90  # Google's free tier allows 100 embedding requests per minute


def build_store(file_bytes, filename):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        path = tmp.name

    pages = PyPDFLoader(path).load()
    if len(pages) > MAX_PAGES:
        raise ValueError(f"This PDF has {len(pages)} pages; the limit is {MAX_PAGES}.")
    for page in pages:
        page.metadata["source"] = filename

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No text found. Scanned PDFs (images of pages) aren't supported.")
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"This PDF is too long ({len(chunks)} chunks; the limit is {MAX_CHUNKS}). Try a shorter file.")

    store = Chroma(collection_name=f"upload-{uuid.uuid4().hex}", embedding_function=embeddings)
    store.add_documents(chunks)
    return store