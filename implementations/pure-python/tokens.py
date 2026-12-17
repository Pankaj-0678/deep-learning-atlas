from collections import Counter


def merge(pieces, pair):
    result = []
    i = 0
    while i < len(pieces):
        if tuple(pieces[i:i+2]) == pair:
            result.append("".join(pair))
            i += 2
        else:
            result.append(pieces[i])
            i += 1
    return result


def learn(words, rounds):
    rows = [list(word) for word in words]
    rules = []
    for _ in range(rounds):
        counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        rules.append(pair)
        rows = [merge(row, pair) for row in rows]
    return rules, rows


def encode(text, vocab, width):
    ids = [vocab.get(word, 1) for word in text.split()[:width]]
    padding = [0] * (width - len(ids))
    return ids + padding, [1] * len(ids) + padding


print(learn(["bike", "bike", "biking"], 3))
vocab = {"dogs": 2, "chase": 3, "bikes": 4}
print(encode("dogs chase", vocab, 3))
