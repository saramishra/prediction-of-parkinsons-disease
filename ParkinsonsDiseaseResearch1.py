#!/usr/bin/env python
# coding: utf-8

# In[5]:


#!pip install pandas
import pandas as pd
import numpy as np
#!pip install matplotlib
import matplotlib.pyplot as plt
#!pip install seaborn
import seaborn as sns
import matplotlib.ticker as mticker


# In[3]:


df= pd.read_csv("parkinsons_disease_data.csv")
df.head()


# In[4]:


df.columns


# # **Data Visulisation**

# In[6]:


encoded_features = ['Ethnicity', 'EducationLevel'] 

fig, axes = plt.subplots(1, 2, figsize=(10, 2))

for i, feature in enumerate(encoded_features):
    ax = axes[i]
    sns.countplot(x=feature, data=df, ax=ax)

    ax.set_title(f'Distribution of {feature.capitalize()}')
    ax.set_xlabel(f'{feature.capitalize()} (encoded)')
    ax.set_ylabel('Count')


# In[7]:


symptom_columns = [ 'Smoking', 'FamilyHistoryParkinsons', 'TraumaticBrainInjury', 'Hypertension', 'Diabetes', 'Depression', 'Stroke', 'Tremor', 'Rigidity', 'Bradykinesia', 'PosturalInstability', 'Constipation']


# In[8]:


# Define grid size (3 columns, 6 rows)
num_plots = len(symptom_columns)
rows = (num_plots // 3) + (num_plots % 3 > 0)  # Calculate required rows dynamically
cols = 3  # Fixed 3 columns

# Create a figure with subplots
fig, axes = plt.subplots(rows, cols, figsize=(15, 15))  # Adjust size
axes = axes.flatten()  # Flatten 2D array to 1D for easy iteration

# Loop through symptoms and create each subplot
for idx, symptom in enumerate(symptom_columns):
    crosstab = pd.crosstab(df[symptom], df['Diagnosis'], normalize='index') * 100
    
    # Store plot in current subplot
    ax = crosstab.plot(kind='bar', stacked=True, colormap='Set2', ax=axes[idx])

    # Add percentage labels on bars
    for bars in ax.containers:
        for bar in bars:
            height = bar.get_height()  # Get bar height (percentage)
            if height > 0:  # Avoid labeling zero-height bars
                ax.text(
                    bar.get_x() + bar.get_width()/2,  # X position (center of bar)
                    bar.get_y() + height / 2,  # Y position (middle of the bar)
                    f'{height:.1f}%',  # Format as percentage (1 decimal place)
                    ha='center', va='center', fontsize=10, color='black', fontweight='bold'
                )

    # Formatting
    ax.set_title(f'Proportion of Diagnosis by {symptom}')
    ax.set_xlabel(f'{symptom} (0 = No, 1 = Yes)')
    ax.set_ylabel('Percentage')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['No', 'Yes'])
    ax.set_yticks(range(0, 110, 10))
    ax.set_ylim(0, 100)
    ax.legend(title='Diagnosis', labels=['No', 'Yes'])

# Hide empty subplots (if any)
for i in range(idx + 1, len(axes)):
    fig.delaxes(axes[i])

# Adjust layout
plt.tight_layout()
plt.show()


# In[9]:


import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# List of columns to plot
columns_to_plot = ["BMI", "AlcoholConsumption", "PhysicalActivity", "DietQuality", "SleepQuality",
                   "SystolicBP", "DiastolicBP", "CholesterolTotal", "CholesterolLDL", 
                   "CholesterolHDL", "CholesterolTriglycerides", "UPDRS", "MoCA"]

# Define number of columns and rows
n_cols = 3
n_rows = int(np.ceil(len(columns_to_plot) / n_cols))  # Calculate required rows

# Create subplots
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5.5, n_rows * 5), sharey=False)
axes = axes.flatten()  # Flatten in case of multiple rows

# Loop through each column and create a box plot
for i, column in enumerate(columns_to_plot):
    box_plot = sns.boxplot(
        x="Diagnosis", y=column, hue="Diagnosis",
        data=df, palette="coolwarm", ax=axes[i], linewidth=2, legend=False
    )

    # Calculate statistics (Q1, Q2 (median), Q3)
    stats = df.groupby('Diagnosis')[column].describe(percentiles=[.25, .5, .75])

    for diagnosis in stats.index:
        median = stats.loc[diagnosis, '50%']
        q1 = stats.loc[diagnosis, '25%']
        q3 = stats.loc[diagnosis, '75%']

        axes[i].text(diagnosis, median, f'{median:.1f}', ha='center', va='center',
                     fontsize=10, color='black', fontweight='bold')
        axes[i].text(diagnosis, q1, f'{q1:.1f}', ha='center', va='center',
                     fontsize=10, color='black', fontweight='bold')
        axes[i].text(diagnosis, q3, f'{q3:.1f}', ha='center', va='center',
                     fontsize=10, color='black', fontweight='bold')

    axes[i].set_title(f"{column} Distribution by Diagnosis")
    axes[i].set_xlabel("Diagnosis (0 = No, 1 = Yes)")
    axes[i].set_ylabel(column)
    axes[i].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.1f}'))

# Hide unused subplots if any
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()


# # **Chi-Square Feature Selection + Models**

# In[12]:


# Drop unwanted columns (features) and define target
x = df.drop(["PatientID", "Diagnosis", "DoctorInCharge"], axis=1)  # Features
y = df["Diagnosis"]   # Target column


# In[13]:


# =====================
# Chi-Square Feature Selection + Models
# =====================
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# 1. Scale features to [0,1] because chi2 requires non-negative values
scaler = MinMaxScaler()
x_scaled = scaler.fit_transform(x)

# 2. Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Chi-Square Feature Selection (select top k features)  
selector = SelectKBest(score_func=chi2, k=10)
x_train_chi2 = selector.fit_transform(x_train, y_train)
x_test_chi2 = selector.transform(x_test)

# Get selected feature names
selected_features = x.columns[selector.get_support()]
print("Selected Features:", list(selected_features))

# 4. Define models
models1 = {
    "LogReg": LogisticRegression(max_iter=5000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
}

# 5. Train & evaluate
results = {}
for name, model in models1.items():
    model.fit(x_train_chi2, y_train)
    y_pred = model.predict(x_test_chi2)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n===== {name} =====")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))



# In[14]:


# 2. Train-test split
x_train2, x_test2, y_train2, y_test2 = train_test_split(
    x_scaled, y, test_size=0.1, random_state=42, stratify=y
)

# 3. Chi-Square Feature Selection (select top k features)
k = 10  # you can tune this number
selector2= SelectKBest(score_func=chi2, k=k)
x_train_chi22 = selector2.fit_transform(x_train2, y_train2)
x_test_chi22 = selector2.transform(x_test2)

# Get selected feature names
selected_features1 = x.columns[selector2.get_support()]
print("Selected Features:", list(selected_features1))

# 4. Define models
models2= {
    "Random Forest": RandomForestClassifier(n_estimators=200,max_depth=10, random_state=42),
}

# 5. Train & evaluate
results = {}
for name, model in models2.items():
    model.fit(x_train_chi22, y_train2)
    y_pred2 = model.predict(x_test_chi22)

    acc = accuracy_score(y_test2, y_pred2)
    results[name] = acc
    print(f"\n===== {name} =====")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test2, y_pred2))
    print("Classification Report:\n", classification_report(y_test2, y_pred2))


# # **Cross Validation Score**

# In[16]:


from sklearn.model_selection import cross_val_score

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree": DecisionTreeClassifier(max_depth=6),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
}

# Cross-validation for each model
for name, model in models.items():
    scores = cross_val_score(model, x_scaled, y, cv=10)
    print(f"{name} CV Mean Accuracy: {scores.mean():.2f}")

