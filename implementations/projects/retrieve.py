"""Extractive retrieval-augmented QA over an original, fictional field log."""
import math
import re
from collections import Counter

records = [
    ("Orchid", "launch", "Tuesday"),
    ("Orchid", "destination", "Coral Bay"),
    ("Kite", "launch", "Friday"),
    ("Kite", "destination", "Pearl Point"),
]
def words(text):
    return re.findall("[a-z]+",text.lower())
corpus = [words(" ".join(row)) for row in records]
df = Counter(token for doc in corpus for token in set(doc))

def vector(tokens):
    return {t:n*(math.log((1+len(records))/(1+df[t]))+1)
            for t,n in Counter(tokens).items()}
def cosine(a,b):
    dot = sum(x*b.get(t,0) for t,x in a.items())
    norm = lambda v: math.sqrt(sum(x*x for x in v.values()))
    return dot/(norm(a)*norm(b)) if a and b else 0.

def answer(question):
    q = set(words(question))
    ranked = sorted(range(len(records)),
                    key=lambda i: cosine(vector(q),vector(corpus[i])),reverse=True)
    matches = [i for i in ranked if set(corpus[i][:2]) <= q]
    if len(matches)!=1:
        return "Insufficient evidence", None
    i = matches[0]
    entity, field, value = records[i]
    return f"{entity} {field} is {value}.", i+1

for query, expected in [
        ("What is Orchid launch day?", 1),
        ("Kite destination?", 4),
        ("What is Orchid fuel?", None),
        ("Launch day?", None)]:
    result, source = answer(query)
    print(query, result, "evidence", source)
    assert source == expected
