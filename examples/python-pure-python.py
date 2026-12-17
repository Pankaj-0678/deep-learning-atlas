def predict(distance, rate):
    return distance * rate


def error(rides, rate):
    total = 0
    for distance, actual in rides:
        guess = predict(distance, rate)
        gap = abs(guess - actual)
        total += gap
    return total


rides = [(1, 3), (2, 4), (3, 6), (4, 7)]
winner = 1
best = error(rides, winner)
for rate in [2, 3]:
    score = error(rides, rate)
    if score < best:
        winner = rate
        best = score

print(winner, best)
print([predict(x, winner) for x in [1, 2, 3, 4]])
