import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style for cleaner plots
sns.set_theme(style="whitegrid")

# Load the 'taxis' dataset (fixing the underscore syntax from the prompt)
df = sns.load_dataset("taxis")

# Inspect the first few rows and dataset structure
print(df.head())
print(df.info())
# 1. Check for missing values and identify columns with missing data
missing_values = df.isnull().sum()
print("Missing values per column:\n", missing_values[missing_values > 0])

# 2. Impute missing values for categorical columns using Mode
# (If any numerical columns had nulls, we would use df['col'].median())
if 'payment' in df.columns and df['payment'].isnull().sum() > 0:
    df['payment'] = df['payment'].fillna(df['payment'].mode()[0])

# 3. Drop rows where critical location columns are missing
critical_cols = ['pickup_borough', 'dropoff_borough', 'pickup_zone', 'dropoff_zone']
df = df.dropna(subset=critical_cols).reset_index(drop=True)

# Verify no missing values remain
print("\nRemaining missing values:", df.isnull().sum().sum())
# Ensure 'pickup' is converted to datetime format before plotting
df['pickup'] = pd.to_datetime(df['pickup'])

# --- 1. Line Chart: Fare over Time ---
# Sorting by pickup timestamp ensures the line connects chronologically without zig-zagging
df_sorted = df.sort_values('pickup')

plt.figure(figsize=(12, 5))
plt.plot(df_sorted['pickup'], df_sorted['fare'], color='teal', linewidth=0.8, alpha=0.8)
plt.title('Taxi Fare Over Time', fontsize=14)
plt.xlabel('Pickup Timestamp', fontsize=12)
plt.ylabel('Fare ($)', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --- 2. Bar Chart: Total Fare by Pickup Borough ---
borough_fare = df.groupby('pickup_borough')['fare'].sum().sort_values(ascending=False)

plt.figure(figsize=(8, 5))
borough_fare.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Total Fare by Pickup Borough', fontsize=14)
plt.xlabel('Pickup Borough', fontsize=12)
plt.ylabel('Total Fare ($)', fontsize=12)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --- 3. Pie Chart: Trip Distribution by Payment Method ---
payment_counts = df['payment'].value_counts()

plt.figure(figsize=(7, 7))
plt.pie(
    payment_counts, 
    labels=payment_counts.index, 
    autopct='%1.1f%%', 
    startangle=140, 
    colors=['#4C72B0', '#DD8452'],
    explode=(0.05, 0)  # Slightly separate the largest slice
)
plt.title('Distribution of Trips by Payment Method', fontsize=14)
plt.tight_layout()
plt.show()

# --- 4. Histogram: Distribution of Distance ---
plt.figure(figsize=(9, 5))
plt.hist(df['distance'], bins=30, color='coral', edgecolor='black', alpha=0.85)
plt.title('Distribution of Trip Distance', fontsize=14)
plt.xlabel('Distance (miles)', fontsize=12)
plt.ylabel('Frequency (Number of Trips)', fontsize=12)
plt.tight_layout()
plt.show()

# --- 5. Box Plot: Tip Distribution by Pickup Borough ---
plt.figure(figsize=(9, 5))
df.boxplot(column='tip', by='pickup_borough', grid=False, patch_artist=True)
plt.title('Distribution of Tip Amounts by Pickup Borough', fontsize=14)
plt.suptitle('')  # Removes default pandas 'Boxplot grouped by...' title
plt.xlabel('Pickup Borough', fontsize=12)
plt.ylabel('Tip Amount ($)', fontsize=12)
plt.tight_layout()
plt.show()
# --- 1. Count Plot: Number of Trips in Each Pickup Borough ---
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='pickup_borough', order=df['pickup_borough'].value_counts().index, palette='viridis')
plt.title('Number of Trips per Pickup Borough', fontsize=14)
plt.xlabel('Pickup Borough', fontsize=12)
plt.ylabel('Trip Count', fontsize=12)
plt.tight_layout()
plt.show()

# --- 2. Scatter Plot: Distance vs. Fare colored by Pickup Borough ---
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x='distance', y='fare', hue='pickup_borough', alpha=0.7)
plt.title('Relationship Between Distance and Fare by Borough', fontsize=14)
plt.xlabel('Distance (miles)', fontsize=12)
plt.ylabel('Fare ($)', fontsize=12)
plt.legend(title='Pickup Borough')
plt.tight_layout()
plt.show()

# --- 3. Heatmap: Correlation Matrix of Numerical Variables ---
num_cols = ['distance', 'fare', 'tip', 'tolls', 'total']
corr_matrix = df[num_cols].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap of Taxi Numerical Features', fontsize=14)
plt.tight_layout()
plt.show()

# --- 4. Pair Plot: Pairwise Relationships colored by Pickup Zone ---
# Filtering to top 5 pickup zones so the legend remains legible
top_5_zones = df['pickup_zone'].value_counts().nlargest(5).index
df_top_zones = df[df['pickup_zone'].isin(top_5_zones)]

pair_cols = ['distance', 'fare', 'tip', 'total', 'pickup_zone']
sns.pairplot(df_top_zones[pair_cols], hue='pickup_zone', palette='Set2', diag_kind='kde')
plt.suptitle('Pairwise Relationships (Top 5 Pickup Zones)', y=1.02, fontsize=14)
plt.show()

# --- 5. Violin Plot: Fare Distribution by Payment Method ---
plt.figure(figsize=(8, 5))
sns.violinplot(data=df, x='payment', y='fare', palette='pastel')
plt.title('Fare Distribution by Payment Method', fontsize=14)
plt.xlabel('Payment Method', fontsize=12)
plt.ylabel('Fare ($)', fontsize=12)
plt.tight_layout()
plt.show()
