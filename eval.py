from rag import ask
import time

TESTS = [
    # RAG paper: should answer
    {"q": "What retriever does the RAG paper use?",
     "expect": "answer", "keywords": ["dense passage retriev"], "source": "rag-paper"},
    {"q": "What are the two RAG formulations?",
     "expect": "answer", "keywords": ["rag-sequence", "rag-token"], "source": "rag-paper"},
    {"q": "Which model is used as the generator in RAG?",
     "expect": "answer", "keywords": ["bart"], "source": "rag-paper"},
    {"q": "How many documents are in the Wikipedia index used by RAG?",
     "expect": "answer", "keywords": ["21"], "source": "rag-paper"},

    # Transformer paper: should answer
    {"q": "What is scaled dot-product attention?",
     "expect": "answer", "keywords": ["softmax"], "source": "attention-is-all-you-need"},
    {"q": "What BLEU score did the big Transformer get on WMT 2014 English-to-German?",
     "expect": "answer", "keywords": ["28.4"], "source": "attention-is-all-you-need"},
    {"q": "What optimizer was used to train the Transformer?",
     "expect": "answer", "keywords": ["adam"], "source": "attention-is-all-you-need"},
    {"q": "Why does the Transformer use multi-head attention?",
     "expect": "answer", "keywords": ["subspace"], "source": "attention-is-all-you-need"},
    {"q": "What type of positional encoding does the Transformer use?",
     "expect": "answer", "keywords": ["sinusoid"], "source": "attention-is-all-you-need"},

    # Not in the papers: should refuse
    {"q": "Who won the 2018 World Cup?", "expect": "refuse"},
    {"q": "How do I bake a chocolate cake?", "expect": "refuse"},
    {"q": "How does BERT pretraining work?", "expect": "refuse"},
]

passed = 0
for t in TESTS:
    r = ask(t["q"])
    answer_text = r["answer"].lower().replace("\u2011", "-")
    refused = len(r["sources"]) == 0

    if t["expect"] == "refuse":
        ok = refused
    else:
        has_keywords = all(k in answer_text for k in t["keywords"])
        right_source = any(t["source"] in src for src, page in r["sources"])
        ok = (not refused) and has_keywords and right_source

    passed += ok
    print("PASS" if ok else "FAIL", "|", t["q"], "| distance", round(r["best_distance"], 3))
    if not ok:
        print("   answer was:", r["answer"][:300])
    time.sleep(10)

print(f"\n{passed}/{len(TESTS)} passed")