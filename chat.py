from rag import ask

while True:
    question = input("\nAsk (or 'quit'): ").strip()
    if question.lower() in {"quit", "exit"}:
        break
    if not question:
        continue

    result = ask(question)
    print("\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for src, page in result["sources"]:
            print(f" - {src} p.{page}")