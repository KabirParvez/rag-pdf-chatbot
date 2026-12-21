import json
import random
import re
import time

from rag import db, model

data = db.get()
chunks = list(zip(data["documents"], data["metadatas"]))


def usable(text):
    letters = sum(c.isalpha() for c in text)
    years = len(re.findall(r"\b(?:19|20)\d{2}\b", text))
    return (
        len(text) > 500
        and letters / len(text) > 0.7
        and years < 3
        and "arXiv" not in text
        and "Proceedings" not in text
    )


usable_chunks = [(t, m) for t, m in chunks if usable(t)]
print(f"{len(usable_chunks)} usable chunks out of {len(chunks)}")

random.seed(42)
sampled = random.sample(usable_chunks, min(45, len(usable_chunks)))

PROMPT = """Below is a passage from a research paper. Write ONE question that this passage answers.
Rules:
- The question must make sense on its own to someone who has not seen the passage.
- Name the specific model, method or paper it concerns (for example "the Transformer" or "RAG"). Never write "the described model", "this passage" or "the text".
- Do not copy any phrase of more than three words from the passage.
- Ask about a concrete fact or idea from the paper's own content, never about its citations or references.
- If the passage is a bibliography, a table, or a fragment with no clear fact, return exactly: SKIP

Passage:
{text}"""

eval_set = []
for text, metadata in sampled:
    if len(eval_set) >= 30:
        break
    question = model.invoke(PROMPT.format(text=text)).content.strip()
    if question.upper().startswith("SKIP"):
        print("(skipped)")
        time.sleep(2)
        continue
    eval_set.append(
        {"question": question, "source": metadata["source"], "page": metadata["page"] + 1}
    )
    print(question)
    time.sleep(2)

with open("eval_set.json", "w", encoding="utf-8") as file:
    json.dump(eval_set, file, indent=2)

print(f"Saved {len(eval_set)} questions to eval_set.json")