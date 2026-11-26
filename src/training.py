import time
import numpy as np
import keras
from keras import layers


# 72 hours of history as input, the next 24 hours as output
INPUT_HOURS = 72
OUTPUT_HOURS = 24

TARGET = "T (degC)"
TIME_FEATURES = ["hour sin", "hour cos", "day sin", "day cos"]

# All input features: T, p, rh, SWDR, rain, wx, wy + 4 time features
N_FEATURES = 11

# Training: at most 30 epochs, stop after 5 epochs without improvement
MAX_EPOCHS = 30
PATIENCE = 5

# Same random seed for every evaluation, so differences come from the hyperparameters
SEED = 42

# Search space for the hyperparameter optimization: list = choices, tuple = (min, max)
SEARCH_SPACE = {
    "hidden_size": [16, 32, 64, 128],
    "lstm_layers": [1, 2, 3],
    "dropout": (0.0, 0.4),
    "learning_rate": (0.0001, 0.01),
    "batch_size": [32, 64, 128],
}

# Number of trained models per HPO method
N_EVALUATIONS = 30


def make_windows(df):
    # Cut the data into windows: past 72 h of all features -> next 24 h of temperature

    past_data = df.to_numpy()
    future_data = df[TIME_FEATURES].to_numpy()
    target_data = df[TARGET].to_numpy()

    X_past, X_future, y = [], [], []

    # Move the window forward 1 hour at a time
    for start in range(len(df) - INPUT_HOURS - OUTPUT_HOURS + 1):
        end = start + INPUT_HOURS

        X_past.append(past_data[start:end])
        X_future.append(future_data[end:end + OUTPUT_HOURS])
        y.append(target_data[end:end + OUTPUT_HOURS])

    # float32 uses half the memory and is what Keras uses
    X_past = np.array(X_past, dtype="float32")
    X_future = np.array(X_future, dtype="float32")
    y = np.array(y, dtype="float32")

    return X_past, X_future, y


def calculate_errors(y_true, y_pred, mean, std):
    # MAE and RMSE in °C

    # Turn the scaled values back into °C
    y_true_c = y_true * std[TARGET] + mean[TARGET]
    y_pred_c = y_pred * std[TARGET] + mean[TARGET]

    errors = y_pred_c - y_true_c
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return mae, rmse


def gate_add_norm(x, skip, hidden_size, dropout):
    # Dropout + gate + skip connection + normalisation (used after every TFT block)

    x = layers.Dropout(dropout)(x)

    # Gate (GLU): sigmoid between 0 and 1 decides how much of x passes
    gate = layers.Dense(hidden_size, activation="sigmoid")(x)
    value = layers.Dense(hidden_size)(x)
    x = layers.Multiply()([gate, value])

    out = layers.Add()([skip, x])
    out = layers.LayerNormalization()(out)

    return out


def grn(x, hidden_size, dropout):
    # Gated Residual Network: two dense layers + gate + skip connection

    # Skip connection must have the same size as the output
    if x.shape[-1] == hidden_size:
        skip = x
    else:
        skip = layers.Dense(hidden_size)(x)

    h = layers.Dense(hidden_size, activation="elu")(x)
    h = layers.Dense(hidden_size)(h)

    return gate_add_norm(h, skip, hidden_size, dropout)


def variable_selection(x, hidden_size, dropout):
    # Variable Selection Network: learns one weight per feature and combines the features

    n_features = x.shape[-1]

    # One weight per feature for every time step (softmax: between 0 and 1, sum = 1)
    weights = grn(x, hidden_size, dropout)
    weights = layers.Dense(n_features, activation="softmax")(weights)

    # Each feature gets its own Dense layer: 1 value -> vector of size hidden_size
    embedded = []
    for i in range(n_features):
        feature = x[:, :, i:i + 1]
        embedded.append(layers.Dense(hidden_size)(feature))

    # Shape (batch, time, n_features, hidden_size)
    embedded = keras.ops.stack(embedded, axis=2)

    # Weighted sum over the features -> shape (batch, time, hidden_size)
    weights_expanded = keras.ops.expand_dims(weights, axis=-1)
    out = keras.ops.sum(embedded * weights_expanded, axis=2)

    return out, weights


def lstm_encoder_decoder(past, future, hidden_size, n_layers, dropout):
    # Encoder LSTM reads the past, decoder LSTM continues from its memory through the future

    encoded = past
    decoded = future

    for _ in range(n_layers):
        # return_state=True also gives the memory (h and c) at the end of the past
        encoded, state_h, state_c = layers.LSTM(hidden_size, return_sequences=True, return_state=True)(encoded)
        decoded = layers.LSTM(hidden_size, return_sequences=True)(decoded, initial_state=[state_h, state_c])

    # One sequence of 72 + 24 = 96 time steps
    lstm_out = layers.Concatenate(axis=1)([encoded, decoded])
    lstm_in = layers.Concatenate(axis=1)([past, future])

    return gate_add_norm(lstm_out, lstm_in, hidden_size, dropout)


def build_tft(hparams):
    # Build and compile the full TFT model from a dictionary of hyperparameters

    hidden_size = hparams["hidden_size"]
    num_heads = hparams["num_heads"]
    lstm_layers = hparams["lstm_layers"]
    dropout = hparams["dropout"]
    learning_rate = hparams["learning_rate"]

    past_input = keras.Input(shape=(INPUT_HOURS, N_FEATURES))
    future_input = keras.Input(shape=(OUTPUT_HOURS, len(TIME_FEATURES)))

    # 1. Variable selection for the past and the future inputs
    past, _ = variable_selection(past_input, hidden_size, dropout)
    future, _ = variable_selection(future_input, hidden_size, dropout)

    # 2. LSTM encoder-decoder -> 96 time steps
    lstm_out = lstm_encoder_decoder(past, future, hidden_size, lstm_layers, dropout)

    # 3. Multi-head attention (causal mask: no hour can look at later hours)
    attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=hidden_size // num_heads, dropout=dropout)
    attn_out = attention(lstm_out, lstm_out, use_causal_mask=True)
    attn_out = gate_add_norm(attn_out, lstm_out, hidden_size, dropout)

    # 4. Final GRN + skip connection from the LSTM output
    out = grn(attn_out, hidden_size, dropout)
    out = gate_add_norm(out, lstm_out, hidden_size, dropout)

    # 5. Keep the 24 future steps and predict one temperature for each
    out = out[:, INPUT_HOURS:, :]
    out = layers.Dense(1)(out)
    out = layers.Reshape((OUTPUT_HOURS,))(out)

    # 6. Add the last measured temperature (column 0): the model predicts the change from it
    last_t = past_input[:, -1:, 0]
    out = out + last_t

    model = keras.Model([past_input, future_input], out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse", metrics=["mae"])

    return model


def build_lstm(hparams):
    # Build and compile the seq2seq LSTM (encoder-decoder) from a dictionary of hyperparameters

    hidden_size = hparams["hidden_size"]
    lstm_layers = hparams["lstm_layers"]
    dropout = hparams["dropout"]
    learning_rate = hparams["learning_rate"]

    past_input = keras.Input(shape=(INPUT_HOURS, N_FEATURES))
    future_input = keras.Input(shape=(OUTPUT_HOURS, len(TIME_FEATURES)))

    encoded = past_input
    decoded = future_input

    # Encoder reads the past, decoder starts from its memory (h and c) and goes through the future hours
    for _ in range(lstm_layers):
        encoded, state_h, state_c = layers.LSTM(hidden_size, dropout=dropout, return_sequences=True, return_state=True)(encoded)
        decoded = layers.LSTM(hidden_size, dropout=dropout, return_sequences=True)(decoded, initial_state=[state_h, state_c])

    # One value for each of the 24 future hours
    out = layers.Dense(1)(decoded)
    out = layers.Reshape((OUTPUT_HOURS,))(out)

    # Add the last measured temperature (column 0): the model predicts the change from it
    last_t = past_input[:, -1:, 0]
    out = out + last_t

    model = keras.Model([past_input, future_input], out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse", metrics=["mae"])

    return model


def train_model(model, hparams, train_data, val_data):
    # Train the model with early stopping, return the history and the training time

    X_past_train, X_future_train, y_train = train_data
    X_past_val, X_future_val, y_val = val_data

    # Stop when val_loss has not improved for PATIENCE epochs, keep the best weights
    early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

    # Halve the learning rate when val_loss has not improved for 2 epochs
    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)

    start = time.time()

    history = model.fit(
        [X_past_train, X_future_train],
        y_train,
        validation_data=([X_past_val, X_future_val], y_val),
        epochs=MAX_EPOCHS,
        batch_size=hparams["batch_size"],
        callbacks=[early_stopping, reduce_lr],
        verbose=2,
    )

    train_time = time.time() - start

    return history, train_time


def train_and_evaluate(hparams, train_data, val_data):
    # Build, train and score one configuration (used by all HPO methods)

    # Free the memory of the previous model and reset the random seed
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    model = build_lstm(hparams)
    history, train_time = train_model(model, hparams, train_data, val_data)

    # Best validation loss = the epoch that early stopping restored
    val_loss = min(history.history["val_loss"])

    return model, val_loss, train_time
