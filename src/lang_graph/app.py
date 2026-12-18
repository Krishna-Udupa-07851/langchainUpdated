docs = [
    "Refunds are processed within 5 working days.",
    "Reset your password from the settings page.",
    "Orders ship within 2 working days.",
    "Items can be returned with 14 days of delivery."
]

STOP = {"how", "long", "for", "a", "the", "to", "do", "you", "is"}

def search(query, docs):
    terms = [w for w in query.lower().split() if w not in STOP]
    scored = [(sum(t in d.lower() for t in terms), d) for d in docs]
    score, doc = max(scored, key=lambda x: x[0])
    return doc if score > 0 else None

print(search("When can I return the item?", docs))