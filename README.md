# RAG PDF Chatbot

Ask questions about your own PDFs. Answers come only from the documents, cite the source file and page, and off-topic questions get an honest “I don't know based on these documents” instead of a guess.

## How it works

The project has two phases. During ingestion, `ingest.py` loads every PDF in `data/` page by page, splits the text into overlapping chunks, embeds each chunk with Google Gemini embeddings, and stores the text, vectors and source/page metadata in a local Chroma vector store. During querying, the question is embedded with the same model, the closest chunks are retrieved, and chunks above a measured distance cutoff are discarded. If nothing relevant remains, the chatbot refuses without calling the LLM. Otherwise, the retrieved chunks and question are sent to a Groq-hosted model with a prompt that requires answering only from the supplied context.

## Stack

- Python 3.13 and uv
- LangChain
- Groq (`openai/gpt-oss-120b`) for chat
- Google Gemini embeddings (`gemini-embedding-001`)
- Chroma vector store

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and run:

   ```bash
   uv sync
   ```

2. Create a `.env` file in the project root:

   ```env
   GROQ_API_KEY=your_groq_api_key
   GOOGLE_API_KEY=your_google_api_key
   ```

3. Put your PDFs in the `data/` folder.

## Usage

```bash
python ingest.py   # Build the vector store from data/
python chat.py     # Ask questions in the terminal
python eval.py     # Run the evaluation set
```

Ingestion embeds chunks in batches with pauses to respect the Google free-tier rate limit, so the first build can take a few minutes.

## Example

```text
Ask: What retriever does the RAG paper use?

The RAG paper uses the Dense Passage Retriever (DPR) as its retriever.

Sources:
 - data\rag-paper.pdf p.2
 - data\rag-paper.pdf p.3
 - data\rag-paper.pdf p.4
```

## Evaluation

| Setting or result | Value |
|---|---:|
| Chunk size | 1,000 characters |
| Chunk overlap | 150 characters |
| Distance cutoff | 0.75 |
| Evaluation questions | 12 |
| Evaluation result | 12/12 passed |

eval.py pauses between questions to stay under Groq's token-per-minute limit.

The evaluation set contains nine answerable questions with keyword and source checks, plus three questions that should be refused. In testing, answerable questions had best retrieval distances of roughly 0.36–0.54, while clearly unrelated questions scored roughly 0.88–0.93. A 0.75 cutoff sits between those groups. An earlier 0.6 cutoff incorrectly blocked a valid question at 0.618, which is why the threshold was moved.

## Design decisions

- **Two defences against wrong answers.** The distance cutoff rejects clearly unrelated questions before an LLM call. The prompt handles near-misses where a topic is mentioned in the documents but not actually explained.
- **Page-level citations.** Source and page metadata are preserved through chunking so every grounded answer can show where it came from.
- **Repeatable behaviour.** The chat model runs at temperature 0, and the pipeline is structured around a reusable `ask` function so the CLI, evaluation script and a future UI can share the same logic.
- **Rate-limit-aware ingestion.** Embedding requests are batched with pauses for the Google free tier.
- **Privacy.** API keys, the local vector store and user PDFs are git-ignored.

## Limitations

- Keyword-based evaluation checks are crude and can pass a wrong answer or fail a correct paraphrase.
- Vague questions such as “What is the main idea?” can still produce a guessed answer.
- The distance cutoff is tuned for this embedding model and document set; it should be re-measured if either changes.
- The deprecated `langchain-community` PDF loader should be migrated.
- There is no web UI yet.

## Upgrades

### Incremental ingestion
`ingest.py` keeps a local `manifest.json` with a SHA-256 hash of every PDF plus the chunking and embedding settings used to build the store. On each run it compares `data/` with the manifest: new files are embedded and added, changed files have their old chunks deleted and re-embedded, removed files have their chunks deleted, and unchanged files are skipped. If the settings change, the store is rebuilt from scratch so old and new chunks are never mixed. Re-running with no changes finishes in seconds with no embedding calls, where a full rebuild previously took about two minutes. Adding a third PDF embedded only its 82 chunks (137 to 219), and removing it returned the store to 137.

If you ever reset the store, delete `chroma_db/` and `manifest.json` together.

### Conversation memory
Follow-up questions such as "How does it work?" are rewritten into standalone questions using the last three turns, so retrieval searches for the full meaning. The rewrite costs one extra LLM call per follow-up, and refused turns are not added to the history.

### Retrieval experiments
I compared hybrid retrieval (BM25 keyword search plus vector search, merged with reciprocal rank fusion) against vector-only search. On 21 questions generated by an LLM from random chunks of the documents, both found the source page in the top 4 results 19 times out of 21. On 6 exact-term questions (numbers, model names), both scored 6/6. Hybrid never beat vector-only, so it is switched off (`USE_HYBRID = False` in `rag.py`) to keep the pipeline simple. Model-written questions are easier than real user questions, and a "hit" is page-level, so these numbers are a rough comparison, not a benchmark.

## Roadmap

- Streamlit web UI and deployment
