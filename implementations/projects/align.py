"""Learn key-to-value retrieval from scratch. Requires NumPy only."""
import numpy as np

# The keys red/blue/green have a different scalar price in every record.
# Row q asks for the price of key q. The desired order is always canonical.
rng = np.random.default_rng(18)
eye = np.eye(3)
prices = rng.uniform(-1, 1, size=(64, 3))
train = prices[:48]
test = prices[48:]


def objective(weights, data, order):
    # Query projection (3,3), key table (3,3), values (3, records).
    keys = eye[order]
    values = data[:, order].T
    scores = weights @ keys.T / np.sqrt(3)
    mass = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = mass / mass.sum(axis=1, keepdims=True)
    prediction = p @ values
    error = prediction - data.T
    loss = .5 * np.mean(error**2)
    dp = (error / error.size) @ values.T
    ds = p * (dp - (p * dp).sum(axis=1, keepdims=True))
    dw = ds @ keys / np.sqrt(3)
    return loss, dw, p, prediction.T


def main():
    weights = np.zeros((3, 3))
    order = np.array([0, 1, 2])
    # A numerical check detects a missing scale or mean reduction.
    direction = np.zeros_like(weights)
    direction[0, 0] = 1e-5
    high = objective(weights + direction, train, order)[0]
    low = objective(weights - direction, train, order)[0]
    initial, gradient, _, _ = objective(weights, train, order)
    assert np.isclose(gradient[0, 0], (high-low)/2e-5)
    for _ in range(500):
        _, gradient, _, _ = objective(weights, train, order)
        weights -= 1.5 * gradient
    # Move keys and their values together, then check the query order is intact.
    loss, _, p, pred = objective(weights, test, np.array([2, 0, 1]))
    np.testing.assert_allclose(pred, objective(weights, test, order)[3], atol=1e-12)
    print("Initial train loss", initial, "held-out loss", loss)
    print("Attention for keys green, red, blue", p)
    print("Retrieved", pred[0], "expected", test[0])
    return loss


if __name__ == "__main__":
    main()
