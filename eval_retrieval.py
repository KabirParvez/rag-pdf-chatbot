import json

from rag import MAX_DISTANCE, bm25_search, db, rrf


# Load generated questions and their expected source pages.
with open("eval_set.json", encoding="utf-8") as file:
    eval_set = json.load(file)

vector_hits = 0
hybrid_hits = 0

# Retrieve vector and hybrid results, then check their top four documents.
for case in eval_set:
    question = case["question"]
    results = db.similarity_search_with_score(question, k=10)
    vec = [doc for doc, score in results if score <= MAX_DISTANCE]
    hyb = rrf([vec, bm25_search(question, k=10)]) if vec else []

    vector_hit = any(
        doc.metadata["source"] == case["source"]
        and doc.metadata["page"] + 1 == case["page"]
        for doc in vec[:4]
    )
    hybrid_hit = any(
        doc.metadata["source"] == case["source"]
        and doc.metadata["page"] + 1 == case["page"]
        for doc in hyb[:4]
    )

    vector_hits += vector_hit
    hybrid_hits += hybrid_hit

    if vector_hit != hybrid_hit:
        print(
            f"DIFFERS | vector: {vector_hit} | hybrid: {hybrid_hit} | {question}"
        )

# Report hit@4 totals for both retrieval methods.
print(f"Vector hit@4: {vector_hits}/{len(eval_set)}")
print(f"Hybrid hit@4: {hybrid_hits}/{len(eval_set)}")