"""TensorFlow and Keras. Gate order is forget, input, candidate, output."""
import tensorflow as tf

dtype = tf.float64
weights = tf.constant([[[.1, .4]], [[.2, -.3]], [[-.2, .5]], [[.3, .1]]], dtype=dtype)
initial = [weights, tf.zeros_like(weights[:, :, :1])]
xs = tf.constant([[[1.]], [[-1.]], [[1.]]], dtype=dtype)


def evaluate(params):
    w, b = params
    h = tf.zeros_like(b[0])
    cell = tf.zeros_like(h)
    for x in tf.unstack(xs):
        joined = tf.concat([h, x], axis=0)
        a = w @ joined + b
        f = tf.sigmoid(a[0])
        i = tf.sigmoid(a[1])
        candidate = tf.tanh(a[2])
        o = tf.sigmoid(a[3])
        cell = f * cell + i * candidate
        h = o * tf.tanh(cell)
    return .5 * (h[0, 0] - .2)**2, h


if __name__ == "__main__":
    params = [tf.Variable(x) for x in initial]
    optimizer = tf.keras.optimizers.SGD(learning_rate=.01)
    for step in range(20):
        with tf.GradientTape() as tape:
            loss, _ = evaluate(params)
        gradients = tape.gradient(loss, params)
        if step == 0:
            print("Initial loss and gradients", loss, gradients)
        optimizer.apply_gradients(zip(gradients, params))
    print("Final training loss and hidden state", evaluate(params))
