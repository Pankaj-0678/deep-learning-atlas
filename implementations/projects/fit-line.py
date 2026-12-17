"""Learn a dispatch delay and travel rate. Python 3.10+, standard library."""
from math import sqrt


# Synthetic rides with small timing offsets. The last two distances lie beyond
# those used to fit the line, so we can inspect extrapolation separately.
train = [(1, 4.2), (2, 5.8), (3, 8.1), (4, 9.9), (5, 12.2), (6, 13.8)]
validation = [(2.5, 7.1), (4.5, 10.8)]
test = [(7, 16.1), (8, 17.9)]


def mse_and_gradient(rows, rate, delay):
    errors = [rate * km + delay - minutes for km, minutes in rows]
    count = len(rows)
    mse = sum(e * e for e in errors) / count
    d_rate = 2 * sum(x * e for (x, _), e in zip(rows, errors)) / count
    d_delay = 2 * sum(errors) / count
    return mse, d_rate, d_delay


def train_line(rows, step_size, steps=400):
    rate, delay = 0., 0.
    for step in range(steps):
        mse, dr, dd = mse_and_gradient(rows, rate, delay)
        # Update both parameters using one snapshot of the errors.
        rate -= step_size * dr
        delay -= step_size * dd
    return rate, delay


def run():
    candidates = []
    for step_size in [0.001, 0.01, 0.04]:
        model = train_line(train, step_size)
        val_mse = mse_and_gradient(validation, *model)[0]
        print("Step size", step_size, "validation MSE", val_mse)
        candidates.append((val_mse, step_size, model))

    # Choose a step size without consulting the test targets.
    _, step_size, (rate, delay) = min(candidates)
    print("Chosen step", step_size, "minutes/km", rate, "packing", delay)
    baseline = sum(y for x, y in train) / len(train)
    test_rmse = sqrt(mse_and_gradient(test, rate, delay)[0])
    baseline_rmse = sqrt(mse_and_gradient(test, 0., baseline)[0])
    print("Test RMSE in minutes", test_rmse, "constant baseline", baseline_rmse)
    for km, actual in test:
        print("km", km, "observed", actual, "predicted", rate * km + delay)
    return rate, delay, test_rmse, baseline_rmse


if __name__ == "__main__":
    run()
