from random import Random


def estimate(p, draws, seed=7):
    if not 0 <= p <= 1 or draws < 1:
        raise ValueError("Use a probability and at least one draw")
    generator = Random(seed)
    count = 0
    for _ in range(draws):
        if generator.random() < p:
            count += 1
    return count / draws


for n in [10, 100, 10000]:
    print(n, estimate(0.2, n))
