# SALES PREDICTION USING MACHINE LEARNING

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# STEP 2: LOAD DATASET

data = pd.read_csv(
    "Dataset/Sample - Superstore.csv",
    encoding="latin1"
)


# STEP 3: UNDERSTAND THE DATASET

print("\nFirst Five Records:")
print(data.head())

print("\nDataset Columns:")
print(data.columns)

print("\nDataset Information:")
data.info()

print("\nDataset Shape:")
print(data.shape)

print("\nStatistical Description:")
print(data.describe())


# STEP 4: DATA CLEANING

# Remove duplicate records
data = data.drop_duplicates()

# Remove missing values
data = data.dropna(
    subset=['Quantity', 'Discount', 'Sales']
)

# Convert columns into numeric format
data['Quantity'] = pd.to_numeric(data['Quantity'], errors='coerce')
data['Discount'] = pd.to_numeric(data['Discount'], errors='coerce')
data['Sales'] = pd.to_numeric(data['Sales'], errors='coerce')

# Remove invalid numeric values
data = data.dropna(
    subset=['Quantity', 'Discount', 'Sales']
)

# Remove invalid records
data = data[
    (data['Quantity'] > 0) &
    (data['Discount'] >= 0) &
    (data['Sales'] >= 0)
]

print("\nDataset Shape After Cleaning:")
print(data.shape)


# STEP 5: FEATURE SELECTION

X = data[['Quantity', 'Discount']]
y = data['Sales']

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())


# STEP 6: TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# STEP 7: CREATE LINEAR REGRESSION MODEL

model = LinearRegression()


# STEP 8: TRAIN THE MODEL

model.fit(X_train, y_train)

print("\nModel Training Completed!")


# STEP 9: DISPLAY MODEL PARAMETERS

print("\nIntercept:", model.intercept_)
print("Coefficients:", model.coef_)


# STEP 10: MAKE PREDICTIONS

y_pred = model.predict(X_test)

print("\nPredicted Sales:")
print(y_pred[:10])


# STEP 11: COMPARE ACTUAL AND PREDICTED VALUES

comparison = pd.DataFrame({
    'Actual Sales': y_test.values,
    'Predicted Sales': y_pred
})

print("\nActual vs Predicted Sales:")
print(comparison.head(10))


# STEP 12: MODEL EVALUATION

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)


# STEP 13: VISUALIZATION

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()


# STEP 14: NEW ORDER PREDICTION

new_order = pd.DataFrame({
    'Quantity': [5],
    'Discount': [0.10]
})

predicted_sales = model.predict(new_order)

print("\nNew Order Details:")
print(new_order)

print("Predicted Sales:", predicted_sales[0])