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
    price_output = Dense(
        forecast_days, name="five_day_forecast"
    )(x)
    direction_output = Dense(
        forecast_days, activation="sigmoid", name="direction_probability"
    )(x)

    model = Model(
        inputs,
        {
            "five_day_forecast": price_output,
            "direction_probability": direction_output
        }
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "five_day_forecast": "mse",
            "direction_probability": "binary_crossentropy"
        },
        loss_weights={
            "five_day_forecast": 1.0,
            "direction_probability": 0.35
        },
        metrics={
            "five_day_forecast": ["mae"],
            "direction_probability": ["accuracy"]
        }
    )
    return model
