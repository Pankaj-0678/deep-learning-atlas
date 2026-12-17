def forward(x1, x2):
    scores = [x1 - x2, x2 - x1]
    hidden = [max(0, score) for score in scores]
    return hidden, sum(hidden)


for x1 in [0, 1]:
    for x2 in [0, 1]:
        print((x1, x2), forward(x1, x2))
