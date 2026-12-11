"""
Multiple Linear Regression using the provided dataset.

Run:
    pip install -r requirements.txt
    python "multiple regression.py"
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from math import sqrt
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    # Load the dataset
    data = pd.read_csv("dataset.csv")

    # Independent variables and dependent variable
    X = data[["X1", "X2", "X3"]]
    y = data["Y"]

    # Create and train the multiple linear regression model
    model = LinearRegression()
    model.fit(X, y)

    # Predict Y for all observations
    predictions = model.predict(X)

    # Display regression equation
    print("\nMULTIPLE LINEAR REGRESSION")
    print("-" * 45)
    print(f"Intercept (b0): {model.intercept_:.4f}")
    for feature, coefficient in zip(X.columns, model.coef_):
        print(f"Coefficient of {feature}: {coefficient:.4f}")

    print("\nRegression Equation:")
    print(
        f"Y = {model.intercept_:.4f} "
        f"+ ({model.coef_[0]:.4f} * X1) "
        f"+ ({model.coef_[1]:.4f} * X2) "
        f"+ ({model.coef_[2]:.4f} * X3)"
    )

    # Evaluate model performance on the same dataset
    r2 = r2_score(y, predictions)
    mse = mean_squared_error(y, predictions)
    rmse = sqrt(mse)
    mae = mean_absolute_error(y, predictions)

    print("\nMODEL PERFORMANCE")
    print("-" * 45)
    print(f"R-squared (R2): {r2:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")

    # Compare actual and predicted values
    results = pd.DataFrame({
        "Actual Y": y,
        "Predicted Y": predictions,
        "Residual": y - predictions,
    })

    print("\nACTUAL VS PREDICTED VALUES")
    print("-" * 45)
    print(results.round(3).to_string(index=False))

    # Plot actual versus predicted values using Seaborn
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 6))
    ax = sns.scatterplot(
        x=y,
        y=predictions,
        s=85,
        label="Observations"
    )

    limits = [
        min(y.min(), predictions.min()) - 2,
        max(y.max(), predictions.max()) + 2,
    ]
    sns.lineplot(
        x=limits,
        y=limits,
        ax=ax,
        linestyle="--",
        linewidth=2,
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual Y")
    ax.set_ylabel("Predicted Y")
    ax.set_title("Multiple Linear Regression: Actual vs Predicted")
    ax.legend()
    plt.tight_layout()
    plt.savefig("seaborn_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
