from smalltalk import handle

DOCS = ["rag-paper.pdf", "attention-is-all-you-need.pdf"]


def reply(msg, profile):
    return handle(msg, profile, DOCS)


p = {}
assert "Hi" in reply("Hi", p) and "call you" in reply("hello", {})
assert "Nice to meet you, Kabir" in reply("my name is kabir", p)
assert reply("what's my name?", p) == "Your name is Kabir."
assert "Kabir" in reply("hey Kabir", p)
assert reply("I'm Sara", {}) is None
assert reply("I am Indian", {}) is None

# These must go to the document search, not small talk
assert reply("I'm confused about attention", {}) is None
assert reply("hey what is attention", {}) is None
assert reply("my name is Sam and what is attention?", {}) is None
assert reply("What retriever does the RAG paper use?", {}) is None

q = {}
assert reply("my age is 22", q) == "Got it, you're 22."
assert reply("I'm 22 years old", {}) == "Got it, you're 22."
assert reply("what's my age?", q) == "You're 22."
assert reply("I live in Srinagar", q) == "Got it, you live in Srinagar."
assert "Srinagar" in reply("what do you know about me", q)
assert reply("forget my age", q) == "Done, I've forgotten your age."
assert "don't know your age" in reply("how old am I", q)
assert reply("forget everything", q).startswith("Done")
assert reply("what do you know about me", q).startswith("You haven't told me")

# these must go to the document search, not memory
assert reply("I'm 3 steps behind on attention", {}) is None
assert reply("how old is the transformer paper?", {}) is None

calls = []


def fake(message, pending):
    calls.append(message)
    if message == "I am Kabir and I am 22":
        return {"is_about_user": True, "name": "kabir", "age": 22}
    if message == "I am Indian":
        return {"is_about_user": True, "nationality": "indian"}
    if message == "I am Sam":
        return {"is_about_user": True, "clarify": "Is Sam your name?"}
    if message == "yes my name" and pending:
        return {"is_about_user": True, "name": "Sam"}
    if message == "I want to know about RAG":
        return {"is_about_user": False}
    if message == "kabir" and pending:
        return {"is_about_user": True, "name": "kabir"}
    return {"is_about_user": True}


def talk(msg, profile):
    return handle(msg, profile, DOCS, extract=fake)


p = {}
assert talk("I am Kabir and I am 22", p) == "Got it: your name is Kabir; you're 22."
assert p["name"] == "Kabir" and p["age"] == "22"

q = {}
talk("I am Indian", q)
assert q.get("nationality") == "Indian" and "name" not in q

r = {}
assert talk("I am Sam", r) == "Is Sam your name?"
assert talk("yes my name", r) == "Got it: your name is Sam."

assert "not sure what you mean" in talk("I am blue banana", {})
assert talk("I want to know about RAG", {}) is None

s = {}
assert talk("what's my name?", s) == "I don't know yet. What's your name?"
assert talk("kabir", s) == "Got it: your name is Kabir."

calls.clear()
assert talk("what is attention?", {}) is None and calls == []
assert talk("What retriever does the RAG paper use?", {}) is None and calls == []

assert "Ask me anything" in reply("cool", {})
assert "Ask me anything" in reply("Okay cool", {})

print("all small-talk tests passed")