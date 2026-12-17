"""TensorFlow with Keras. Deterministic weights match the NumPy example."""
import tensorflow as tf

x = tf.constant([[[1.]], [[-1.]], [[1.]]], dtype=tf.float64)
initial = [[[.5]], [[.8]], [[0.]], [[1.], [-1.]], [[0.], [0.]]]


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
        wx, wh, bh, wy, by = self.params
        h = tf.zeros_like(bh)
        loss, probabilities = 0., []
        for token, target in zip(tf.unstack(x), [1, 0, 1]):
            h = tf.tanh(wx @ token + wh @ h + bh)
            scores = (wy @ h + by)[:, 0]
            logp = tf.nn.log_softmax(scores)
            probabilities.append(tf.exp(logp))
            loss = loss - logp[target]
        return loss, tf.stack(probabilities)


if __name__ == "__main__":
    model = Model()
    print("Loss and probabilities", model(x))
