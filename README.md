# RAG PDF Chatbot

Ask questions about your own PDFs. Answers come only from the documents
and cite file and page; off-topic questions get "I don't know".

## How it works
(2-3 sentences: ingest phase, query phase, in your own words)

## Stack
LangChain, Groq (openai/gpt-oss-120b), Google Gemini embeddings
(gemini-embedding-001), Chroma, uv

## Setup
(uv sync, add GROQ_API_KEY and GOOGLE_API_KEY to .env, put PDFs in data/)

## Usage
python ingest.py
python chat.py
python eval.py

## Evaluation
(your table: chunk_size, overlap, chunks, score, distances)

## Design decisions
- Distance cutoff (0.75): why, and what you measured
- Refusal handling: threshold plus prompt, and why both
- Rate-limit batching

## Limitations
- Keyword-based evaluation is crude
- Vague questions can get a guessed answer
- Deprecated langchain-community loader