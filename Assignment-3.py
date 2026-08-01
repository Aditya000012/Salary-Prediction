# ==========================================
# AI-ML Assignment - 3
# Salary Prediction using Polynomial Regression
# Tasks 1 to 4
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------------
# Task 1: Data Understanding
# ---------------------------------------------------------
print("--- Task 1: Data Understanding ---\n")

# 1. Load the dataset using Pandas
df = pd.read_csv('Position_Salaries.csv')

# 2. Display the first five records
print("First 5 records of the dataset:")
print(df.head(), "\n")

# 3. Identify Input Feature and Target Variable
# Input Feature: Level (Position is redundant as Level encodes it numerically)
# Target Variable: Salary
print("Input Feature: Level")
print("Target Variable: Salary\n")

# 4. Display dataset information and summary statistics
print("Dataset Information:")
df.info()
print("\nSummary Statistics:")
print(df.describe(), "\n")


# ---------------------------------------------------------
# Task 2: Data Preprocessing
# ---------------------------------------------------------
print("--- Task 2: Data Preprocessing ---\n")

# 1. Check for missing values
print("Missing values in the dataset:")
print(df.isnull().sum(), "\n")

# 2. Select the appropriate feature(s) and target variable
# Reshaping X to be a 2D array as required by scikit-learn
X = df[['Level']].values 
y = df['Salary'].values

# 3. Split the dataset into 80% training and 20% testing
# Using random_state for reproducible results
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training data shape (X, y): {X_train.shape}, {y_train.shape}")
print(f"Testing data shape (X, y): {X_test.shape}, {y_test.shape}\n")


# ---------------------------------------------------------
# Task 3: Model Development
# ---------------------------------------------------------
print("--- Task 3: Model Development ---\n")

# 1. Transform the input feature using Polynomial Features (Degree = 3)
poly_reg = PolynomialFeatures(degree=3)
X_poly_train = poly_reg.fit_transform(X_train)
X_poly_test = poly_reg.transform(X_test)

# 2. Train a Polynomial Regression model
lin_reg = LinearRegression()
lin_reg.fit(X_poly_train, y_train)

# 3. Predict salaries for the test dataset
y_pred = lin_reg.predict(X_poly_test)
print("Predicted salaries for the test dataset:")
print(y_pred, "\n")


# ---------------------------------------------------------
# Task 4: Model Evaluation
# ---------------------------------------------------------
print("--- Task 4: Model Evaluation ---\n")

# 1. Evaluate using Mean Squared Error (MSE) and R2 Score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2) Score: {r2:.4f}\n")

# 2. Scatter plot of the original data & Polynomial Regression Curve
# Generating a dense grid for a smooth polynomial curve
X_grid = np.arange(min(X), max(X), 0.1).reshape(-1, 1)
X_grid_poly = poly_reg.transform(X_grid)
y_grid_pred = lin_reg.predict(X_grid_poly)

plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='red', label='Original Data')
plt.plot(X_grid, y_grid_pred, color='blue', label='Polynomial Regression Curve (Degree 3)')
plt.title('Salary vs Position Level (Polynomial Regression)')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# 3. Observations based on model performance
print("Observations:")
print("1. The Polynomial Regression curve effectively captures the non-linear, exponential growth of salaries at higher position levels, which a standard linear model would fail to represent.")
print("2. By utilizing a polynomial degree of 3, the model achieves a tight fit to the training data points without suffering from extreme overfitting, resulting in a reliable R-squared score.")
print("3. The steep increase in salary from Level 8 to Level 10 is accurately reflected by the upward curvature of the prediction line.")