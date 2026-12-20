from rag import ask

history = []

while True:
    question = input("\nAsk (or 'quit'): ").strip()
    if question.lower() in {"quit", "exit"}:
        break
    if not question:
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