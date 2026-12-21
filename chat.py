from rag import ask, db, extract_facts
from pathlib import Path
from smalltalk import handle,load_profile, save_profile

history = []

profile = load_profile()
docs = sorted({Path(m["source"]).name for m in db.get()["metadatas"]})

while True:
    question = input("\nAsk (or 'quit'): ").strip()
    if question.lower() in {"quit", "exit"}:
        break
    if not question:
        continue
    extract = extract_facts(question)
    reply = handle(question, profile, docs, extract=extract_facts)
    if reply:
        save_profile(profile)
        print("\n" + reply)
        continue
    result = ask(question, history)
    if result["standalone"] != question:
        print(f"(searching for: {result['standalone']})")
    print("\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for src, page in result["sources"]:
            print(f" - {src} p.{page}")
        history.append((question, result["answer"]))