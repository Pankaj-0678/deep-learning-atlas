"""TensorFlow with Keras. Deterministic weights match the NumPy example."""
from tempfile import TemporaryDirectory
import tensorflow as tf

x = tf.constant([[2.]], dtype=tf.float64)
initial = [[[.5]], [[0.]], [[3.]], [[-1.]]]


class Model(tf.keras.Model):
    def __init__(self):
        super().__init__(dtype="float64")
        self.params = []
        for m in initial:
            tensor = tf.constant(m, dtype=tf.float64)
            self.params.append(self.add_weight(
                shape=tensor.shape, initializer=tf.keras.initializers.Constant(tensor)
            ))

    def call(self, x):
        w, b, u, c = self.params
        h = tf.nn.relu(w @ x + b)
        out = u @ h + c
        return .5 * (out[0, 0] - 1.) ** 2, out


if __name__ == "__main__":
    model = Model()
    optimizer = tf.keras.optimizers.SGD(learning_rate=.01)
    for step in range(20):
        with tf.GradientTape() as tape:
            probe, output = model(x)
            objective = probe
        gradients = tape.gradient(objective, model.trainable_variables)
        if step == 0:
            print("Initial", probe, output, "training gradients", gradients)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    with TemporaryDirectory() as folder:
        path = folder + "/model.weights.h5"
        model.save_weights(path)
        restored = Model()
        restored(x)  # Build variables before restoring.
        restored.load_weights(path)
        print("Final objective probe and output", restored(x, training=False))
