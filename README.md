# RAG PDF Chatbot

Ask questions about your own PDFs. Answers come only from the documents
and cite file and page; off-topic questions get "I don't know".

## How it works
(2-3 sentences: ingest phase, query phase, in your own words)

## Stack
LangChain, Groq (openai/gpt-oss-120b), Google Gemini embeddings
(gemini-embedding-001), Chroma, uv

## Setup
1. Install [uv](https://docs.astral.sh/uv/) and run `uv sync`
2. Create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_groq_key
   GOOGLE_API_KEY=your_google_ai_studio_key
   ```
3. Put your PDFs in the `data/` folder

## Usage
```powershell
python ingest.py   # build the vector store from data/ (takes a few minutes: rate-limit batching)
python chat.py     # ask questions in the terminal
python eval.py     # run the evaluation set
```

## Example
```
Ask: What retriever does the RAG paper use?

The RAG paper uses the Dense Passage Retriever (DPR) as its retriever.

Sources:
 - data\rag-paper.pdf p.2
 - data\rag-paper.pdf p.3
 - data\rag-paper.pdf p.4
```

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