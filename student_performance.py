import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

# Step 1: Fetch Student Performance dataset
student_performance = fetch_ucirepo(id=320)

# Step 2: Create DataFrame
X = student_performance.data.features
y = student_performance.data.targets

df = pd.concat([X, y], axis=1)

# Step 3: Remove duplicates
df.drop_duplicates(inplace=True)

# Step 4: Handle missing values
for col in df.columns:
    if df[col].dtype == 'object':
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    else:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

# Step 5: Set graph style
sns.set_style("whitegrid")

# Graph 1: Distribution of Final Grades
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="G3", bins=15, kde=True)
plt.title("Distribution of Final Grades")
plt.show()

# Graph 2: Study Time vs Final Grade
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="studytime", y="G3")
plt.title("Study Time vs Final Grade")
plt.show()

# Graph 3: Gender vs Final Grade
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="sex", y="G3")
plt.title("Gender vs Final Grade")
plt.show()

# Graph 4: Absences vs Final Grade
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="absences", y="G3")
plt.title("Absences vs Final Grade")
plt.show()

# Graph 5: Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    df.select_dtypes(include='number').corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.show()

# Graph 6: Previous Grade vs Final Grade
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="G2", y="G3")
plt.title("Previous Grade vs Final Grade")
plt.show()
