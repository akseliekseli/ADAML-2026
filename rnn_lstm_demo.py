import numpy as np
import matplotlib.pyplot as plt


class RNN:
    def __init__(self, input_size, hidden_size, output_size, lr=1e-3, seed=1):
        rng = np.random.RandomState(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.Wxh = rng.randn(hidden_size, input_size) / np.sqrt(input_size)
        self.Whh = np.linalg.qr(rng.randn(hidden_size, hidden_size))[0]
        self.Why = rng.randn(output_size, hidden_size) / np.sqrt(hidden_size)
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))
        self.lr = lr

    def forward(self, X):
        # In forward model we feed the data X through the network.
        # X shape: (batch, seq_len, input_size)

        batch, seq_len, _ = X.shape
        h = np.zeros((batch, seq_len + 1, self.hidden_size))
        for t in range(seq_len):
            # Reshaping to correct input shape (batch, input_size)
            xt = X[:, t, :].reshape(batch, -1)
            # compute next hidden: h_t = tanh(Wxh@x_t + Whh@h_{t-1} + bh)
            pre = xt.dot(self.Wxh.T) + h[:, t, :].dot(self.Whh.T) + self.bh.T
            h[:, t + 1, :] = np.tanh(pre)
        # compute output using the last hidden state.
        y_pred = h[:, -1, :].dot(self.Why.T) + self.by.T
        return h, y_pred  # h includes initial zero state at index 0

    def loss(self, y_pred, y_true):
        # MSE
        diff = y_pred - y_true
        return np.mean(diff**2), diff

    def bptt_update(self, X, h, y_pred, y_true):
        # Using backpropagation through time (bptt) to update the weights
        # X: (batch, seq_len, input_size)
        batch, seq_len, _ = X.shape

        # Initializing the gradients
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)

        # dy on outputs (MSE derivative)
        dy = (y_pred - y_true) * (2.0 / y_pred.size)  # shape (batch, output_size)
        # dWhy and dby from last hidden
        # (batch, hidden)
        h_last = h[:, -1, :].reshape(batch, self.hidden_size)
        dWhy += dy.T.dot(h_last)  # (output, hidden)
        dby += dy.T.sum(axis=1, keepdims=True)  # (output,1)

        # backprop into last hidden state
        dh_next = dy.dot(self.Why)  # (batch, hidden)

        # BPTT through time
        # NOTE: As in normal BP, we go the network backwards
        for t in reversed(range(seq_len)):
            ht = h[:, t + 1, :]  # (batch, hidden)
            ht_prev = h[:, t, :]  # (batch, hidden)
            # derivative through tanh
            dt = dh_next * (1 - ht**2)  # (batch, hidden)
            dbh += dt.T.sum(axis=1, keepdims=True)
            # dWxh: sum over batch of dt^T x_t
            xt = X[:, t, :].reshape(batch, -1)
            dWxh += dt.T.dot(xt)  # (hidden, input)
            # dWhh: dt^T h_{t-1}
            dWhh += dt.T.dot(ht_prev)
            # propagate dh to previous time step
            dh_next = dt.dot(self.Whh)

        # Gradient clipping to avoid exploding gradients.
        for grad in (dWxh, dWhh, dWhy, dbh, dby):
            np.clip(grad, -5, 5, out=grad)

        # SGD parameter update
        self.Wxh -= self.lr * dWxh
        self.Whh -= self.lr * dWhh
        self.Why -= self.lr * dWhy
        self.bh -= self.lr * dbh
        self.by -= self.lr * dby

    def train(self, X, y, X_val, y_val, epochs=100, batch_size=32, verbose=True):
        n = X.shape[0]
        losses = []
        val_losses = []
        rng = np.random.RandomState(2)
        for epoch in range(1, epochs + 1):
            # shuffle
            idx = rng.permutation(n)
            X_shuffled = X[idx]
            y_shuffled = y[idx]
            epoch_loss = 0.0

            # Creating batches, feeding through the network,
            # computing loss, and updating the gradients
            for i in range(0, n, batch_size):
                xb = X_shuffled[i : i + batch_size]
                yb = y_shuffled[i : i + batch_size]
                h, y_pred = self.forward(xb)
                loss, _ = self.loss(y_pred, yb)
                epoch_loss += loss * xb.shape[0]
                self.bptt_update(xb, h, y_pred, yb)
            epoch_loss /= n
            losses.append(epoch_loss)
            _, y_pred_val = self.forward(X_val)
            val_loss, _ = self.loss(y_pred_val, y_val)
            val_losses.append(val_loss)
            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
                print(
                    f"Epoch {epoch}/{epochs} - loss: {epoch_loss:.6f} - val loss: {val_loss:.6f}"
                )
        return losses, val_losses


class LSTM:
    def __init__(self, input_size, hidden_size, output_size, lr=1e-3, seed=1):
        rng = np.random.RandomState(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.Wxh = rng.randn(4 * hidden_size, input_size) / np.sqrt(input_size)
        self.Whh = rng.randn(4 * hidden_size, hidden_size) / np.sqrt(hidden_size)
        self.Why = rng.randn(output_size, hidden_size) / np.sqrt(hidden_size)
        self.bh = np.zeros((4 * hidden_size, 1))
        self.bh[:hidden_size] = 1.0
        self.by = np.zeros((output_size, 1))
        self.lr = lr

    def forward(self, X):
        batch, seq_len, _ = X.shape
        H = np.zeros((batch, seq_len + 1, self.hidden_size))
        C = np.zeros_like(H)
        gates = np.zeros((batch, seq_len, 4 * self.hidden_size))

        for t in range(seq_len):
            pre = X[:, t, :].dot(self.Wxh.T) + H[:, t, :].dot(self.Whh.T) + self.bh.T

            gates[:, t, : 3 * self.hidden_size] = 1 / (
                1 + np.exp(-pre[:, : 3 * self.hidden_size])
            )
            gates[:, t, 3 * self.hidden_size :] = np.tanh(
                pre[:, 3 * self.hidden_size :]
            )

            F_t, I_t, O_t, C_tilde_t = np.split(gates[:, t, :], 4, axis=1)

            C[:, t + 1, :] = F_t * C[:, t, :] + I_t * C_tilde_t
            H[:, t + 1, :] = O_t * np.tanh(C[:, t + 1, :])

        y_pred = H[:, -1, :].dot(self.Why.T) + self.by.T
        return (H, C, gates), y_pred

    def loss(self, y_pred, y_true):
        diff = y_pred - y_true
        return np.mean(diff**2), diff

    def bptt_update(self, X, cache, y_pred, y_true):
        H, C, gates = cache
        batch, seq_len, _ = X.shape

        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh = np.zeros_like(self.bh)

        dy = (y_pred - y_true) * (2.0 / y_pred.size)
        dWhy = dy.T.dot(H[:, -1, :])
        dby = dy.T.sum(axis=1, keepdims=True)

        dH_next = dy.dot(self.Why)
        dC_next = np.zeros((batch, self.hidden_size))

        for t in reversed(range(seq_len)):
            F_t, I_t, O_t, C_tilde_t = np.split(gates[:, t, :], 4, axis=1)
            tanh_C_t = np.tanh(C[:, t + 1, :])

            dC_t = dC_next + dH_next * O_t * (1 - tanh_C_t**2)

            dpre_F = dC_t * C[:, t, :] * F_t * (1 - F_t)
            dpre_I = dC_t * C_tilde_t * I_t * (1 - I_t)
            dpre_O = dH_next * tanh_C_t * O_t * (1 - O_t)
            dpre_C_tilde = dC_t * I_t * (1 - C_tilde_t**2)

            dpre = np.concatenate(
                (dpre_F, dpre_I, dpre_O, dpre_C_tilde),
                axis=1,
            )

            dWxh += dpre.T.dot(X[:, t, :])
            dWhh += dpre.T.dot(H[:, t, :])
            dbh += dpre.T.sum(axis=1, keepdims=True)

            dH_next = dpre.dot(self.Whh)
            dC_next = dC_t * F_t

        for grad in (dWxh, dWhh, dWhy, dbh, dby):
            np.clip(grad, -5, 5, out=grad)

        self.Wxh -= self.lr * dWxh
        self.Whh -= self.lr * dWhh
        self.Why -= self.lr * dWhy
        self.bh -= self.lr * dbh
        self.by -= self.lr * dby

    def train(self, X, y, X_val, y_val, epochs=100, batch_size=32, verbose=True):
        n = X.shape[0]
        losses = []
        val_losses = []
        rng = np.random.RandomState(2)

        for epoch in range(1, epochs + 1):
            idx = rng.permutation(n)
            X_shuffled = X[idx]
            y_shuffled = y[idx]
            epoch_loss = 0.0

            for i in range(0, n, batch_size):
                xb = X_shuffled[i : i + batch_size]
                yb = y_shuffled[i : i + batch_size]

                cache, y_pred = self.forward(xb)
                loss, _ = self.loss(y_pred, yb)
                epoch_loss += loss * xb.shape[0]

                self.bptt_update(xb, cache, y_pred, yb)

            epoch_loss /= n
            losses.append(epoch_loss)

            _, y_pred_val = self.forward(X_val)
            val_loss, _ = self.loss(y_pred_val, y_val)
            val_losses.append(val_loss)

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
                print(
                    f"Epoch {epoch}/{epochs} - loss: {epoch_loss:.6f}"
                    f" - val loss: {val_loss:.6f}"
                )

        return losses, val_losses


def generate_signal_sequences(n_points=5000, dt=0.1, noise_std=0.1, seed=0):
    rng = np.random.RandomState(seed)
    t = np.arange(n_points) * dt
    signal = (1 + 0.3 * np.sin(0.2 * t)) * np.sin(t) + 0.3 * np.sin(2.5 * t)
    data = signal + noise_std * rng.randn(n_points)
    return t, signal, data


# Split the raw signal before constructing overlapping windows.
noise_std = 0.1
t, signal, data = generate_signal_sequences(noise_std=noise_std)
seq_len = 40
train_end = int(0.7 * len(data))
val_end = int(0.85 * len(data))
datasets = []
for segment in (data[:train_end], data[train_end:val_end], data[val_end:]):
    windows = np.lib.stride_tricks.sliding_window_view(segment, seq_len + 1)
    X = windows[:, :-1, None].copy()
    y = windows[:, -1, None].copy()
    datasets.append((X, y))
X_train, y_train = datasets[0]
X_val, y_val = datasets[1]
X_test, y_test = datasets[2]

# Targets are the next noisy observations
rnn = RNN(input_size=1, hidden_size=24, output_size=1, lr=1e-2)
lstm = LSTM(input_size=1, hidden_size=24, output_size=1, lr=1e-2)

persistence_loss, _ = rnn.loss(X_test[:, -1, :], y_test)
mean_loss, _ = rnn.loss(X_test.mean(axis=1), y_test)
print(f"Persistence MSE: {persistence_loss:.6f}")
print(f"Window mean MSE: {mean_loss:.6f}")
print(f"Observation-noise variance: {noise_std**2:.6f}")

n_plot = 200
target_start = 49
t_test = t[val_end + seq_len :]
t_plot = t_test[target_start : target_start + n_plot]


# Train and plot for different prediction horizons.
fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, sharey=True)
for ax, (name, model) in zip(axes, (("RNN", rnn), ("LSTM", lstm))):
    print(f"\n{name}")
    losses, val_losses = model.train(X_train, y_train, X_val, y_val)
    _, y_pred_test = model.forward(X_test)
    test_loss, _ = model.loss(y_pred_test, y_test)
    print(f"Test MSE: {test_loss:.6f}")

    ax.plot(
        t_plot,
        signal[val_end + seq_len + target_start :][:n_plot],
        color="black",
        label="Clean signal",
    )

    # Forecast for different prediction horizons
    for horizon in (1, 10, 50):
        context_start = target_start - horizon + 1
        context = X_test[context_start : context_start + n_plot].copy()
        for k in range(horizon):
            _, y_next = model.forward(context)
            context = np.concatenate((context[:, 1:, :], y_next[:, None, :]), axis=1)
        forecast = y_next[:, 0]
        forecast_mse = np.mean(
            (forecast - y_test[target_start : target_start + n_plot, 0]) ** 2
        )
        print(f"{horizon}-step prediction MSE: {forecast_mse:.6f}")
        ax.plot(t_plot, forecast, label=f"{horizon}-step prediction")

    ax.set(
        xlabel="Time",
        ylabel="Signal",
        title=f"{name} predicting at different pred horizons",
    )
    ax.legend()

fig.tight_layout()
fig.savefig("rnn_lstm_pred.png")
plt.show()
