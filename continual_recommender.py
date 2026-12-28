import pandas as pd
import numpy as np
import mlflow
from copy import deepcopy
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error

data = pd.read_csv(
    "ml-100k/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)
data = data.sort_values("timestamp").reset_index(drop=True)
print("Dataset loaded successfully")
print("Total records:", len(data))

encoder = OneHotEncoder(handle_unknown="ignore")
X = encoder.fit_transform(data[["user_id", "movie_id"]])
y = data["rating"].values

split = int(len(data) * 0.8)
X_train = X[:split]
y_train = y[:split]
X_stream = X[split:]
y_stream = y[split:]

print("Training records:", X_train.shape[0])
print("Streaming records:", X_stream.shape[0])

model = SGDRegressor(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

static_model = deepcopy(model)
online_model = deepcopy(model)

static_predictions = []
online_predictions = []

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("exp5b-continual-learning-sklearn")

with mlflow.start_run(run_name="Static_vs_Online_Learning"):
    mlflow.log_param("model", "SGDRegressor")
    mlflow.log_param("initial_training_percentage", 80)
    mlflow.log_param("learning_method", "partial_fit")
    mlflow.log_param("update_interval", 1000)

    print("\nStarting continual learning...\n")

    for i in range(X_stream.shape[0]):
        X_new = X_stream[i:i+1]
        actual_rating = y_stream[i]

        static_prediction = static_model.predict(X_new)[0]
        online_prediction = online_model.predict(X_new)[0]

        static_prediction = np.clip(static_prediction, 1, 5)
        online_prediction = np.clip(online_prediction, 1, 5)

        static_predictions.append(static_prediction)
        online_predictions.append(online_prediction)

        online_model.partial_fit(X_new, [actual_rating])

        if (i + 1) % 1000 == 0:
            static_mae = mean_absolute_error(
                y_stream[:i+1], static_predictions)
            online_mae = mean_absolute_error(
                y_stream[:i+1], online_predictions)

            mlflow.log_metric("static_mae", static_mae, step=i+1)
            mlflow.log_metric("online_mae", online_mae, step=i+1)

            print(f"Records: {i+1} | "
                  f"Static MAE: {static_mae:.4f} | "
                  f"Online MAE: {online_mae:.4f}")

    static_mae = mean_absolute_error(y_stream, static_predictions)
    online_mae = mean_absolute_error(y_stream, online_predictions)

    mlflow.log_metric("static_mae", static_mae, step=X_stream.shape[0])
    mlflow.log_metric("online_mae", online_mae, step=X_stream.shape[0])

    print("\n================================")
    print(" FINAL RESULTS")
    print("================================")
    print("Static Model MAE :", round(static_mae, 4))
    print("Online Model MAE :", round(online_mae, 4))

    if online_mae < static_mae:
        print("Online model has lower MAE.")
    elif static_mae < online_mae:
        print("Static model has lower MAE.")
    else:
        print("Both models have equal MAE.")

    print("\nResults successfully recorded in MLflow.")
