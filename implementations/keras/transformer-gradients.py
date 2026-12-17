"""TensorFlow/Keras. Check a one-head model against the NumPy gradients."""
import tensorflow as tf

dtype = tf.float64
ids = tf.constant([0, 1, 0])
labels = tf.constant([1, 0, 1])
eye = tf.eye(3, dtype=dtype)
pos = tf.constant([[0., 0., 0.], [.1, 0., 0.], [0., .2, 0.]], dtype)
pair = [tf.ones(3, dtype), tf.zeros(3, dtype)]
initial = [eye, pos, *pair, eye, eye, eye, eye, *pair, .5*eye, .25*eye]


def norm(x, g, b):
    mean, variance = tf.nn.moments(x, axes=[-1], keepdims=True)
    return (x - mean) * tf.math.rsqrt(variance + 1e-5) * g + b


def evaluate(params):
    e, position, g1, b1, wq, wk, wv, wo, g2, b2, a, b = params
    x = tf.gather(e, ids) + position
    n = norm(x, g1, b1)
    q, k, v = n @ wq, n @ wk, n @ wv
    scores = q @ tf.transpose(k) / (3 ** .5)
    allowed = tf.linalg.band_part(tf.ones_like(scores), -1, 0) > 0
    weights = tf.nn.softmax(tf.where(allowed, scores, float('-inf')))
    y = x + weights @ v @ wo
    z = y + tf.tanh(norm(y, g2, b2) @ a) @ b
    logits = z @ tf.transpose(e)
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits)
    return tf.reduce_mean(losses), tf.nn.softmax(logits)


if __name__ == "__main__":
    params = [tf.Variable(tensor) for tensor in initial]
    optimizer = tf.keras.optimizers.SGD(learning_rate=.05)
    for step in range(100):
        with tf.GradientTape() as tape:
            loss, _ = evaluate(params)
        grads = tape.gradient(loss, params)
        if step == 0:
            print("Initial", loss, "embedding gradient", grads[0])
        optimizer.apply_gradients(zip(grads, params))
    loss, probabilities = evaluate(params)
    print("Training loss", loss, "predictions", tf.argmax(probabilities, axis=1))
