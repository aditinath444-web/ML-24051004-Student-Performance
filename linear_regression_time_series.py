import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

sns.set_style("whitegrid")

# QUESTION 1: Linear Regression

x = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 2, 5, 4, 5])

model = LinearRegression()
model.fit(x, y)

y_pred = model.predict(x)

print("Linear Regression")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='blue', label='Actual Data')
plt.plot(x, y_pred, color='red', label='Regression Line')

plt.title("Linear Regression Graph")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.legend()
plt.savefig("linear_regression.png")
plt.show()


# QUESTION 2: Time Series Trend Analysis

years = np.array([2019, 2020, 2021, 2022, 2023]).reshape(-1, 1)
sales = np.array([10, 12, 15, 14, 19])

model2 = LinearRegression()
model2.fit(years, sales)

trend = model2.predict(years)

future_year = np.array([[2024]])
forecast = model2.predict(future_year)

print("\nTime Series Analysis")
print("2024 Forecast Sales:", forecast[0])

plt.figure(figsize=(8, 5))
plt.plot(years, sales, marker='o', color='blue',
         label='Actual Sales')
plt.plot(years, trend, color='red',
         linestyle='--', label='Trend Line')

plt.scatter(2024, forecast[0], color='green',
            label='2024 Forecast')

plt.title("Time Series Trend Analysis")
plt.xlabel("Year")
plt.ylabel("Sales (in Crores)")
plt.xticks([2019, 2020, 2021, 2022, 2023, 2024])
plt.legend()
plt.savefig("time_series.png")
plt.show()
