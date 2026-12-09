
import pandas as pd

# Load dataset
df = pd.read_csv("Flights.csv", nrows=100)

# Display first five rows
print("\nFIRST FIVE ROWS:")
print(df.head())

# Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())
