"""Run with Python and TensorFlow. Keras Dense takes one example per row."""
from tempfile import TemporaryDirectory

import tensorflow as tf

dtype = tf.float64
x = tf.constant([[1., 0.], [0., 1.], [2., 1.]], dtype=dtype)
target = tf.constant([[1., -1.], [4.5, 2.], [3., 6.]], dtype=dtype)


def make_model():
    # Dense computes rows @ kernel + bias. Its kernel is (in, out).
    rows = tf.keras.Input(shape=(2,), dtype=dtype)
    hidden = tf.keras.layers.Dense(3, activation="relu", dtype=dtype)(rows)
    outputs = tf.keras.layers.Dense(2, dtype=dtype)(hidden)
    model = tf.keras.Model(rows, outputs)
    model.set_weights([
        tf.constant([[1., -1., 1.], [-1., 2., 1.]], dtype=dtype),
        tf.constant([.5, -.5, -.5], dtype=dtype),
        tf.constant([[1., -1.], [2., 1.], [1., 2.]], dtype=dtype),
        tf.constant([0., .5], dtype=dtype),
    ])
    return model


def objective(prediction, targets):
    return .5 * tf.reduce_mean(tf.square(prediction - targets))


if __name__ == "__main__":
    model = make_model()
    optimizer = tf.keras.optimizers.SGD(learning_rate=.06)
    for step in range(20):
        with tf.GradientTape() as tape:
            tape.watch(x)  # x is a constant, so request its derivative explicitly.
            prediction = model(x, training=True)
            loss = objective(prediction, target)
        *grads, dx = tape.gradient(loss, [*model.trainable_variables, x])
        if step == 0:
            print("Predictions, loss", prediction.numpy(), loss.numpy())
            print("Gradients W.T, b, U.T, c", [g.numpy() for g in grads])
            print("Input gradient", dx.numpy())
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        if step == 0:
            print("After one update", objective(model(x), target).numpy())

    with TemporaryDirectory() as folder:
        path = folder + "/model.weights.h5"
        model.save_weights(path)
        restored = make_model()
        restored.load_weights(path)
        tf.debugging.assert_near(restored(x), model(x))
        print("Final training loss", objective(restored(x), target).numpy())
        print("New row (1,1)", restored(tf.ones((1, 2), dtype=dtype)).numpy())
