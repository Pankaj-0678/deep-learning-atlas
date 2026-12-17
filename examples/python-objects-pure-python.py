class RunningMean:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def add(self, value):
        self.total += value
        self.count += 1

    def mean(self):
        if self.count == 0:
            raise ValueError("Add at least one measurement")
        return self.total / self.count


def batches(rows, width):
    if width < 1:
        raise ValueError("Batch size must be positive")
    for start in range(0, len(rows), width):
        yield rows[start:start + width]


def tree_sum(part):
    if isinstance(part, list):
        return sum(tree_sum(item) for item in part)
    return part


train = RunningMean()
validation = RunningMean()
errors = [1, 0, 2, 1, 6]
stream = batches(errors, 2)
for batch in stream:
    for value in batch:
        train.add(value)
    print("Total, count and mean", train.total, train.count, train.mean())

print("Batches left", list(stream))
print("Validation count", validation.count)
print("Nested total", tree_sum([[1, 0], [2, [1, 6]]]))
