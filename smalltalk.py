import re
import json
from pathlib import Path

PROFILE_FILE = Path("user_profile.json")
SLOT_NAMES = ("name", "age", "city", "job", "nationality", "notes")


def save_profile(profile):
    keep = {k: v for k, v in profile.items() if k in SLOT_NAMES}
    PROFILE_FILE.write_text(json.dumps(keep, indent=2), encoding="utf-8")

def load_profile():
    try:
        return json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


GREETINGS = {"hi", "hii", "hiii", "hello", "hey", "yo", "sup", "hola", "salam", "namaste"}
THANKS = {"thanks", "thank you", "thx", "ty", "thanks a lot", "thank you so much", "many thanks"}
BYES = {"bye", "goodbye", "see you", "see ya", "cya", "good night"}
HOW_ARE_YOU = {"how are you", "how are you doing", "how r u", "how's it going", "hows it going", "what's up", "whats up"}
ABOUT_BOT = {"who are you", "what are you", "what can you do", "what do you do", "help", "help me",
             "what can you help with", "how can you help me", "what should i ask"}
MY_NAME = {"what's my name", "whats my name", "what is my name", "do you know my name", "who am i"}
AGE_RE = re.compile(r"\s*(?:my age is|i am|i['’]m|im)\s+(\d{1,3})(?:\s+years?\s+old)?\s*[.!]*\s*", re.I)
CITY_RE = re.compile(r"\s*(?:i live in|i['’]m from|i am from|i['’]m based in|my city is)\s+([A-Za-z][A-Za-z .'-]{1,40}?)\s*[.!]*\s*", re.I)
JOB_RE = re.compile(r"\s*(?:i work as|my job is|my profession is)\s+(?:an?\s+)?([A-Za-z][A-Za-z ./&-]{1,40}?)\s*[.!]*\s*", re.I)
ASK_AGE = {"what's my age", "whats my age", "what is my age", "how old am i", "do you know my age"}
ASK_CITY = {"where do i live", "where am i from", "what's my city", "whats my city", "what is my city"}
ASK_JOB = {"what's my job", "whats my job", "what is my job", "what do i do for a living", "what do i do for work"}
ASK_ALL = {"what do you know about me", "what do you remember about me", "tell me about me", "what have i told you"}
FORGET_ALL = {"forget everything", "forget me", "forget all", "clear my info", "delete my data", "forget everything about me"}
ACKS = {"cool", "ok", "okay", "k", "nice", "great", "awesome", "got it", "i see", "alright",
        "fine", "good", "perfect", "wow", "interesting", "makes sense", "sure", "oh", "hmm",
        "thats cool", "that's cool", "oh ok", "oh okay", "ok cool", "okay cool"}

def summary(profile):
    parts = []
    if profile.get("name"):
        parts.append(f"your name is {profile['name']}")
    if profile.get("age"):
        parts.append(f"you're {profile['age']}")
    if profile.get("nationality"):
        parts.append(f"you're {profile['nationality']}")
    if profile.get("city"):
        parts.append(f"you live in {profile['city']}")
    if profile.get("job"):
        parts.append(f"you work as {profile['job']}")
    for note in profile.get("notes", []):
        parts.append(f'you told me "{note}"')
    if not parts:
        return "You haven't told me anything about yourself yet. Try \"my name is ...\" or \"I'm 22\"."
    return "Here's what I know: " + "; ".join(parts) + "."

def find_slot(message):
    if "?" in message:
        return None
    m = AGE_RE.fullmatch(message)
    if m and 5 <= int(m.group(1)) <= 120:
        return "age", m.group(1)
    m = CITY_RE.fullmatch(message)
    if m:
        return "city", m.group(1).strip().title()
    m = JOB_RE.fullmatch(message)
    if m:
        return "job", m.group(1).strip().lower()
    return None

def normalise(text):
    return re.sub(r"[^\w\s']", "", text.lower()).strip()


def is_greeting(words, name):
    if not words:
        return False
    if words[0] in GREETINGS:
        rest = words[1:]
    elif words[:2] in (["good", "morning"], ["good", "afternoon"], ["good", "evening"]):
        rest = words[2:]
    else:
        return False
    return not rest or rest in (["there"], ["everyone"], ["all"]) or bool(name and rest == [name.lower()])

def find_name(message, words):
    if len(words) > 6:
        return None
    m = re.search(r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z'-]{1,30})", message, re.I)
    return m.group(1).capitalize() if m else None

def clean_facts(data):
    """Validate what the model returned; never trust it blindly."""
    if not isinstance(data, dict):
        return None
    out = {"about_user": bool(data.get("is_about_user"))}
    name = data.get("name")
    if isinstance(name, str) and re.fullmatch(r"[A-Za-z][A-Za-z'-]{1,29}( [A-Za-z][A-Za-z'-]{1,29})?", name.strip()):
        out["name"] = name.strip().title()
    age = data.get("age")
    if str(age).isdigit() and 5 <= int(age) <= 120:
        out["age"] = str(int(age))
    for slot in ("city", "job", "nationality"):
        value = data.get(slot)
        if isinstance(value, str) and 2 <= len(value.strip()) <= 40:
            out[slot] = value.strip().lower() if slot == "job" else value.strip().title()
    notes = data.get("notes")
    if isinstance(notes, list):
        out["notes"] = [n.strip()[:100] for n in notes if isinstance(n, str) and n.strip()][:5]
    clarify = data.get("clarify")
    if isinstance(clarify, str) and clarify.strip():
        out["clarify"] = clarify.strip()[:200]
    return out


def looks_personal(message, words):
    if "?" in message or not words or len(words) > 25:
        return False
    return words[0] in {"i", "im", "i'm", "my", "me", "we"} or words[:2] == ["i", "m"]


def personal_reply(message, profile, extract, pending):
    data = clean_facts(extract(message, pending))
    if data is None:
        return None
    saved = []
    if data.get("name"):
        profile["name"] = data["name"]
        saved.append(f"your name is {data['name']}")
    if data.get("age"):
        profile["age"] = data["age"]
        saved.append(f"you're {data['age']}")
    if data.get("nationality"):
        profile["nationality"] = data["nationality"]
        saved.append(f"you're {data['nationality']}")
    if data.get("city"):
        profile["city"] = data["city"]
        saved.append(f"you live in {data['city']}")
    if data.get("job"):
        profile["job"] = data["job"]
        saved.append(f"you work as {data['job']}")
    notes = profile.setdefault("notes", [])
    for note in data.get("notes", []):
        if note not in notes:
            notes.append(note)
            saved.append(f'noted "{note}"')
    del notes[:-20]
    if saved:
        return "Got it: " + "; ".join(saved) + "."
    if data.get("clarify"):
        profile["pending"] = {"message": message, "question": data["clarify"]}
        return data["clarify"]
    if data["about_user"]:
        if pending:
            return "No problem, I'll leave it for now."
        question = "I'm not sure what you mean. Is that your name, your age, where you live, your job, or something else?"
        profile["pending"] = {"message": message, "question": question}
        return question
    return None

def handle(message, profile, docs,  extract=None):
    """Return a reply for small talk, or None to let the document search handle it."""
    text = normalise(message)
    words = text.split()
    pending = profile.pop("pending", None)
    name = profile.get("name")
    who = f" {name}" if name else ""
    doc_list = ", ".join(docs)

    m = re.fullmatch(r"forget my (name|age|city|job|nationality)", text)
    if m:
        slot = m.group(1)
        if profile.pop(slot, None) is not None:
            return f"Done, I've forgotten your {slot}."
        return f"I didn't have your {slot} saved."
    if text in FORGET_ALL:
        for slot in SLOT_NAMES:
            profile.pop(slot, None)
        return "Done, I've forgotten everything you told me."
    if text in ASK_ALL:
        return summary(profile)
    for slot, asks, template in (
        ("age", ASK_AGE, "You're {}."),
        ("city", ASK_CITY, "You live in {}."),
        ("job", ASK_JOB, "You work as {}."),
    ):
        if text in asks:
            if profile.get(slot):
                return template.format(profile[slot])
            return f"I don't know your {slot} yet. Tell me and I'll remember it."
    found = find_slot(message)
    if found:
        slot, value = found
        profile[slot] = value
        return {"age": f"Got it, you're {value}.",
                "city": f"Got it, you live in {value}.",
                "job": f"Got it, you work as {value}."}[slot]

    new_name = find_name(message, words)
    if new_name:
        profile["name"] = new_name
        return f"Nice to meet you, {new_name}! What would you like to know about {doc_list}?"

    if text in MY_NAME:
        if name:
            return f"Your name is {name}."
        profile["pending"] = {"message": message, "question": "What's your name?"}
        return "I don't know yet. What's your name?"

    if is_greeting(words, name):
        reply = f"Hi{who}! I answer questions about {doc_list} and cite the page for every answer."
        if not name and not profile.get("asked_name"):
            profile["asked_name"] = True
            return reply + " What should I call you?"
        return reply + " What would you like to know?"

    if text in HOW_ARE_YOU:
        return f"Doing well, thanks for asking{who}! What would you like to know about the documents?"
    if text in THANKS:
        return f"You're welcome{who}! Ask me anything else about {doc_list}."
    if text in ACKS:
        return f"Glad that helps{who}! Ask me anything else about {doc_list}."
    if text in BYES:
        return f"Goodbye{who}! Come back any time."
    if text in ABOUT_BOT:
        return (f"I'm a document chatbot. I answer questions using only {doc_list}, "
                "show which file and page each answer came from, and say so when the documents don't cover something. "
                "Try asking about a method, a result, or a definition from the papers.")
    if extract:
        if pending and "?" in message:
            pending = None
        if pending or looks_personal(message, words):
            return personal_reply(message, profile, extract, pending)
    return None