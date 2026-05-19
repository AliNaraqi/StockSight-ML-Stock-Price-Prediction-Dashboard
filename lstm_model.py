import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


def build_sequences(data: np.ndarray, lookback: int = 60):
    """
    Create (X, y) sequences for LSTM training.
    Each X window contains `lookback` timesteps; y is the next value.
    """
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def train_lstm(df: pd.DataFrame, lookback: int = 60, epochs: int = 20, forecast_days: int = 30):
    """
    Train an LSTM model on closing prices and return predictions + metrics.

    Returns
    -------
    dict with keys:
        train_dates, train_actual, train_pred,
        test_dates,  test_actual,  test_pred,
        future_dates, future_pred,
        mae, rmse, mape
    """
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError:
        raise ImportError("TensorFlow is required for LSTM. Install it with: pip install tensorflow")

    close = df["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close)

    split = int(len(scaled) * 0.8)
    train_data = scaled[:split]
    test_data = scaled[split - lookback:]

    X_train, y_train = build_sequences(train_data, lookback)
    X_test, y_test = build_sequences(test_data, lookback)

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")

    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.1,
        callbacks=[es],
        verbose=0,
    )

    # Inverse-transform predictions
    train_pred = scaler.inverse_transform(model.predict(X_train, verbose=0))
    test_pred = scaler.inverse_transform(model.predict(X_test, verbose=0))
    test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))

    # Metrics on test set
    mae = float(mean_absolute_error(test_actual, test_pred))
    rmse = float(np.sqrt(mean_squared_error(test_actual, test_pred)))
    mape = float(np.mean(np.abs((test_actual - test_pred) / test_actual)) * 100)

    # Future forecast
    last_sequence = scaled[-lookback:]
    future_preds = []
    current_seq = last_sequence.copy()
    for _ in range(forecast_days):
        x_input = current_seq[-lookback:].reshape(1, lookback, 1)
        next_val = model.predict(x_input, verbose=0)[0, 0]
        future_preds.append(next_val)
        current_seq = np.append(current_seq, [[next_val]], axis=0)

    future_preds = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1)).flatten()
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq="B")

    dates = df.index
    train_dates = dates[lookback:split]
    test_dates = dates[split:]

    return {
        "train_dates": train_dates,
        "train_actual": train_actual.flatten(),
        "train_pred": train_pred.flatten(),
        "test_dates": test_dates,
        "test_actual": test_actual.flatten(),
        "test_pred": test_pred.flatten(),
        "future_dates": future_dates,
        "future_pred": future_preds,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
    }
