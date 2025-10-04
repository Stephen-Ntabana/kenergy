import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
import joblib

st.title("⚡ Energy Consumption Forecasting App")

uploaded_file = st.file_uploader("Upload CSV (timestamp, value)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    st.info("No file uploaded — please upload your data or place 'energy_3years.csv' in this folder.")
    st.stop()

df['timestamp'] = pd.to_datetime(df['timestamp'])
df.set_index('timestamp', inplace=True)

freq = st.sidebar.selectbox("Frequency", ["Hourly", "Daily", "Weekly", "Monthly"])
mapping = {"Hourly": "H", "Daily": "D", "Weekly": "W", "Monthly": "M"}
df = df.resample(mapping[freq]).sum()

st.line_chart(df)

train_size = int(len(df) * 0.8)
train, test = df.iloc[:train_size], df.iloc[train_size:]

model_choice = st.sidebar.selectbox("Model", ["ARIMA", "LSTM"])
steps = st.sidebar.slider("Forecast horizon", 10, 200, 50)

if st.button("Run Forecast"):
    if model_choice == "ARIMA":
        model = ARIMA(train, order=(5,1,0))
        model_fit = model.fit()
        model_fit.save("arima_energy_model.pkl")
        forecast = model_fit.forecast(steps=len(test))
        mae = mean_absolute_error(test, forecast)
        rmse = np.sqrt(mean_squared_error(test, forecast))
        st.write(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")
        st.line_chart(pd.DataFrame({"Actual": test['value'], "Predicted": forecast}, index=test.index))

    elif model_choice == "LSTM":
        data = df.values
        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(data)
        train_scaled = data_scaled[:train_size]
        test_scaled = data_scaled[train_size:]

        def create_dataset(dataset, look_back=10):
            X, y = [], []
            for i in range(len(dataset)-look_back):
                X.append(dataset[i:i+look_back])
                y.append(dataset[i+look_back])
            return np.array(X), np.array(y)

        look_back = 10
        X_train, y_train = create_dataset(train_scaled, look_back)
        X_test, y_test = create_dataset(test_scaled, look_back)
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        model = Sequential([
            LSTM(50, activation='relu', input_shape=(look_back, 1)),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

        model.save("lstm_energy_model.h5")
        joblib.dump(scaler, "energy_scaler.pkl")

        pred = model.predict(X_test)
        pred_inv = scaler.inverse_transform(pred)
        y_test_inv = scaler.inverse_transform(y_test)

        mae = mean_absolute_error(y_test_inv, pred_inv)
        rmse = np.sqrt(mean_squared_error(y_test_inv, pred_inv))
        st.write(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")

        fig, ax = plt.subplots()
        ax.plot(y_test_inv, label="Actual")
        ax.plot(pred_inv, label="Predicted", color="red")
        ax.legend()
        st.pyplot(fig)
