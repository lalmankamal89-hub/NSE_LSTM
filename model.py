"""LSTM + Multi-Head Attention model."""
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, MultiHeadAttention,
    LayerNormalization, Add, GlobalAveragePooling1D
)

def build_model(lookback, n_features, forecast_days, learning_rate=0.001):
    inputs = Input(shape=(lookback, n_features), name="historical_features")

    x = LSTM(64, return_sequences=True, name="lstm_1")(inputs)
    x = Dropout(0.20)(x)

    attention = MultiHeadAttention(
        num_heads=4, key_dim=16, dropout=0.10, name="multi_head_attention"
    )(x, x)

    x = Add()([x, attention])
    x = LayerNormalization()(x)
    x = LSTM(32, return_sequences=True, name="lstm_2")(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.20)(x)
    outputs = Dense(forecast_days, name="five_day_forecast")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"]
    )
    return model
