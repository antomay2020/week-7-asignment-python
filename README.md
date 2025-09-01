# week-7-asignment-python
import pandas as pd
import numpy as np

# Load the dataset
# Note: The Iris dataset is available in many online repositories
# Let's load it from a URL
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
df = pd.read_csv(url, names=column_names)

# Display the first few rows
print("First 5 rows of the dataset:")
print(df.head())
print("\n" + "="*50 + "\n")

# Explore the structure
print("Dataset information:")
print(df.info())
print("\n" + "="*50 + "\n")

print("Data types:")
print(df.dtypes)
print("\n" + "="*50 + "\n")

# Check for missing values
print("Missing values:")
print(df.isnull().sum())
print("\n" + "="*50 + "\n")

# Since the original Iris dataset is clean, let's create a version with some missing values for demonstration
# and then clean it
df_with_missing = df.copy()

# Introduce some missing values for demonstration
np.random.seed(42)
mask = np.random.random(df_with_missing.shape) < 0.05  # 5% missing values
df_with_missing = df_with_missing.mask(mask)

print("Dataset with introduced missing values:")
print(df_with_missing.isnull().sum())
print("\n" + "="*50 + "\n")

# Clean the dataset
# For numerical columns, fill with mean
numerical_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
for col in numerical_cols:
    df_with_missing[col].fillna(df_with_missing[col].mean(), inplace=True)

# For categorical column, fill with mode
df_with_missing['class'].fillna(df_with_missing['class'].mode()[0], inplace=True)

print("Missing values after cleaning:")
print(df_with_missing.isnull().sum())
print("\n" + "="*50 + "\n")

# Display basic statistics
print("Basic statistics:")
print(df_with_missing.describe())
print("\n" + "="*50 + "\n")

# Display class distribution
print("Class distribution:")
print(df_with_missing['class'].value_counts())
Output Example:

text
First 5 rows of the dataset:
   sepal_length  sepal_width  petal_length  petal_width        class
0           5.1          3.5           1.4          0.2  Iris-setosa
1           4.9          3.0           1.4          0.2  Iris-setosa
2           4.7          3.2           1.3          0.2  Iris-setosa
3           4.6          3.1           1.5          0.2  Iris-setosa
4           5.0          3.6           1.4          0.2  Iris-setosa

==================================================

Dataset information:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 150 entries, 0 to 149
Data columns (total 5 columns):
 #   Column        Non-Null Count  Dtype  
---  ------        --------------  -----  
 0   sepal_length  150 non-null    float64
 1   sepal_width   150 non-null    float64
 2   petal_length  150 non-null    float64
 3   petal_width   150 non-null    float64
 4   class         150 non-null    object 
dtypes: float64(4), object(1)
memory usage: 6.0+ KB
None

==================================================

Data types:
sepal_length    float64
sepal_width     float64
petal_length    float64
petal_width     float64
class            object
dtype: object

==================================================

Missing values:
sepal_length    0
sepal_width     0
petal_length    0
petal_width     0
class           0
dtype: int64

==================================================
Alternative: Using your own CSV file

If you have a local CSV file, you can use this code instead:

python
import pandas as pd

# Load your own dataset
# Replace 'your_dataset.csv' with your actual file path
df = pd.read_csv('your_dataset.csv')

# Display the first few rows
print("First 5 rows:")
print(df.head())

# Check data types and missing values
print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Clean missing values
# Option 1: Drop rows with missing values
df_cleaned = df.dropna()

# Option 2: Fill missing values
# For numerical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in numerical_cols:
    df[col].fillna(df[col].mean(), inplace=True)

# For categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\nAfter cleaning - missing values:")
print(df.isnull().sum())

data visualization
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df['species'] = iris.target
iris_df['species'] = iris_df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

# Create sample time-series data for the line chart
np.random.seed(42)
dates = pd.date_range('2023-01-01', periods=30, freq='D')
sales_data = pd.DataFrame({
    'date': dates,
    'sales': np.random.normal(100, 20, 30).cumsum() + 500
})

# Set up the figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Comprehensive Data Visualization Dashboard', fontsize=16, fontweight='bold')

# 1. Line Chart - Sales Trends Over Time
axes[0, 0].plot(sales_data['date'], sales_data['sales'], 
                marker='o', linewidth=2, markersize=4, color='steelblue')
axes[0, 0].set_title('Sales Trends Over Time', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Date', fontsize=12)
axes[0, 0].set_ylabel('Cumulative Sales ($)', fontsize=12)
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].tick_params(axis='x', rotation=45)

# 2. Bar Chart - Average Sepal Length by Species
species_means = iris_df.groupby('species')['sepal length (cm)'].mean()
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars = axes[0, 1].bar(species_means.index, species_means.values, 
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1)
axes[0, 1].set_title('Average Sepal Length by Species', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Species', fontsize=12)
axes[0, 1].set_ylabel('Average Sepal Length (cm)', fontsize=12)

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{height:.2f}', ha='center', va='bottom', fontweight='bold')

# 3. Histogram - Distribution of Petal Length
axes[1, 0].hist(iris_df['petal length (cm)'], bins=15, 
               color='lightcoral', alpha=0.8, edgecolor='black', linewidth=1.2)
axes[1, 0].set_title('Distribution of Petal Length', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Petal Length (cm)', fontsize=12)
axes[1, 0].set_ylabel('Frequency', fontsize=12)
axes[1, 0].grid(True, alpha=0.3)

# Add mean line
mean_pl = iris_df['petal length (cm)'].mean()
axes[1, 0].axvline(mean_pl, color='red', linestyle='--', linewidth=2, 
                  label=f'Mean: {mean_pl:.2f} cm')
axes[1, 0].legend()

# 4. Scatter Plot - Sepal Length vs Petal Length
species_colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}

for species, color in species_colors.items():
    species_data = iris_df[iris_df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                      species_data['petal length (cm)'],
                      color=color, alpha=0.7, s=60, label=species, edgecolors='black', linewidth=0.5)

axes[1, 1].set_title('Sepal Length vs Petal Length', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Sepal Length (cm)', fontsize=12)
axes[1, 1].set_ylabel('Petal Length (cm)', fontsize=12)
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].legend()

# Add correlation coefficient
correlation = iris_df['sepal length (cm)'].corr(iris_df['petal length (cm)'])
axes[1, 1].text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
               transform=axes[1, 1].transAxes, fontsize=12,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

# Adjust layout and add some padding
plt.tight_layout()
plt.subplots_adjust(top=0.93)
plt.show()

# Print some statistics
print("Dataset Statistics:")
print(f"Total samples: {len(iris_df)}")
print(f"Species distribution:\n{iris_df['species'].value_counts()}")
print(f"\nCorrelation between sepal and petal length: {correlation:.3f}")

load and explore dataset
import pandas as pd
import numpy as np

# Load the Iris dataset (using a direct URL to the dataset)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
iris_df = pd.read_csv(url, names=column_names)

# Display the first few rows
print("First 5 rows of the dataset:")
print(iris_df.head())
print("\n" + "="*50 + "\n")

# Explore the structure
print("Dataset information:")
print(iris_df.info())
print("\n" + "="*50 + "\n")

print("Data types:")
print(iris_df.dtypes)
print("\n" + "="*50 + "\n")

# Check for missing values
print("Missing values:")
print(iris_df.isnull().sum())
print("\n" + "="*50 + "\n")

# Basic statistics
print("Basic statistics:")
print(iris_df.describe())
print("\n" + "="*50 + "\n")

# Check unique values in categorical column
print("Unique classes:")
print(iris_df['class'].unique())
print("\n" + "="*50 + "\n")

# Since this dataset is clean, let me create a slightly modified version with some missing values for demonstration
# Create a copy and introduce some missing values
df_with_missing = iris_df.copy()
np.random.seed(42)  # For reproducibility

# Randomly set 5% of values to NaN in numerical columns
for col in ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']:
    mask = np.random.random(len(df_with_missing)) < 0.05
    df_with_missing.loc[mask, col] = np.nan

print("Dataset with introduced missing values:")
print(df_with_missing.isnull().sum())
print("\n" + "="*50 + "\n")

# Clean the dataset by filling missing values with mean (for numerical) and mode (for categorical)
print("Cleaning the dataset...")

# Fill numerical missing values with mean
for col in ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']:
    df_with_missing[col].fillna(df_with_missing[col].mean(), inplace=True)

print("After filling numerical missing values:")
print(df_with_missing.isnull().sum())
print("\n" + "="*50 + "\n")

# Alternative approach: dropping missing values (commented out since we filled them)
# df_cleaned = df_with_missing.dropna()
# print("After dropping all rows with missing values:")
# print(f"Original shape: {df_with_missing.shape}")
# print(f"Cleaned shape: {df_cleaned.shape}")

print("Final cleaned dataset info:")
print(df_with_missing.info())
print("\n" + "="*50 + "\n")

print("First 5 rows of cleaned dataset:")
print(df_with_missing.head())
