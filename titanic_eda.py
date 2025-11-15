import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset (download Titanic dataset from Kaggle, e.g., 'train.csv')
df = pd.read_csv('train.csv')

# -------------------
# Data Cleaning
# -------------------
print("Initial missing values per column:\n", df.isnull().sum())

# Fill missing Age with median, Embarked with mode, and Cabin (drop; too many missing)
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)

# Convert 'Sex' and 'Embarked' to categorical codes for analysis
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# -------------------
# Exploratory Data Analysis
# -------------------

# 1. Survival Rate
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Counts')
plt.show()

# 2. Survival by Gender
plt.figure(figsize=(6,4))
sns.barplot(x='Sex', y='Survived', data=df)
plt.title('Survival Rate by Gender')
plt.xticks([0,1], ['Male','Female'])
plt.show()

# 3. Survival by Passenger Class
plt.figure(figsize=(6,4))
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title('Survival Rate by Passenger Class')
plt.show()

# 4. Age Distribution and Survival
plt.figure(figsize=(7,5))
sns.histplot(data=df, x='Age', hue='Survived', bins=20, kde=True)
plt.title('Age Distribution by Survival')
plt.show()

# 5. Explore correlation and relationships
print("\nCorrelation Matrix:")
print(df.corr())

plt.figure(figsize=(8,7))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# 6. Survival by Embarked Port
plt.figure(figsize=(6,4))
sns.barplot(x='Embarked', y='Survived', data=df)
plt.title('Survival Rate by Embarked Port')
plt.xticks([0,1,2], ['S','C','Q'])
plt.show()

# -------------------
# Additional Insights
# -------------------

# Family size feature
df['FamilySize'] = df['SibSp'] + df['Parch']
plt.figure(figsize=(7,5))
sns.barplot(x='FamilySize', y='Survived', data=df)
plt.title('Survival Rate by Family Size')
plt.show()

# Age vs Fare colored by Survival
plt.figure(figsize=(7,5))
sns.scatterplot(x='Age', y='Fare', hue='Survived', data=df)
plt.title('Fare vs Age Colored by Survival')
plt.show()

# -------------------
# Print Patterns and Summary
# -------------------
print("\nPatterns & Observations:")
print("- Females had higher survival rates than males.")
print("- Passengers in 1st class had higher survival rates.")
print("- Younger children had greater survival chances.")
print("- Some correlation between fare, class, and survival.")