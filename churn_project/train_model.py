import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score
import joblib


df = pd.read_csv("E:\Customer_Churn_Prediction\data\Telco-Customer-Churn.csv")

df_clean = df.copy()
# print(df_clean)
df_clean["TotalCharges"].dtype
df_clean[df_clean["TotalCharges"].str.strip() == ""]["TotalCharges"].value_counts()

df_clean["TotalCharges"] = pd.to_numeric(
    df_clean["TotalCharges"],
    errors="coerce"           #If pandas finds something that canot be converted into numeric than it will be replace by Nan without giving error.
)
df_clean["TotalCharges"].isnull().sum()

df_clean[df_clean["TotalCharges"].isnull()][
       ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
]

df_clean["TotalCharges"]=df_clean["TotalCharges"].fillna(0)

df_clean["TotalCharges"].isnull().sum()
df_clean["TotalCharges"].dtype

df_clean["customerID"].duplicated().sum()

categorical_columns = df_clean.select_dtypes(
    include="object"
).columns

categorical_columns

for column in categorical_columns:
    print("\n",column)
    print(df_clean[column].unique())   

df_clean.describe()

#Now We are going to perform EDA(Exploratory Data Analysis)

#Churn Distribution
churn_counts = df_clean["Churn"].value_counts()    
churn_percentage = df_clean["Churn"].value_counts(normalize=True)*100  #it gives proportions but when it will multiplied by 100 gives percentage.
print("Churn Distribution:")
print(churn_counts)
print(churn_percentage)

plt.figure(figsize=(6,4))
sns.countplot(data = df_clean, x="Churn")
plt.title("Customer Churn distribution")
plt.xlabel("Churn")
plt.ylabel("Number Of Customers")
plt.tight_layout()
plt.show()

#Churn By contract Type:
plt.figure(figsize=(8,5))

sns.countplot(
    data = df_clean,
    x="Contract",
    hue="Churn"
)
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number Of Customers")
plt.tight_layout()
plt.show()

contract_churn = pd.crosstab(
    df_clean["Contract"],
    df_clean["Churn"],
    normalize="index"  #Calculate percentage across each row.
) * 100

contract_churn

#Churn Vs Tenue We will check how long the customers stays with the company

plt.figure(figsize=(8,5))

sns.boxplot(
    data = df_clean,
    x="Churn",
    y="tenure"
)
plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.tight_layout()
plt.show()

#Churn Vs Monthly Charges
plt.figure(figsize=(8,5))

sns.boxplot(
    data=df_clean,
    x="Churn",
    y="MonthlyCharges"
)
plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.tight_layout()
plt.show()

#Churn vs Internet Service

plt.figure(figsize=(8,5))
sns.boxplot(
    data=df_clean,
    x="InternetService",
    hue="Churn"
)
plt.title("Churn Vs Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

#Churn Vs Tech Support

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df_clean,
    x="TechSupport",
    hue="Churn"
)

plt.title("Customer Churn by Tech Support")
plt.xlabel("Tech Support")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

#Churn vs Payment Method
plt.figure(figsize=(10, 5))

sns.countplot(
    data=df_clean,
    x="PaymentMethod",
    hue="Churn"
)

plt.title("Customer Churn by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")

plt.xticks(rotation=20)

plt.tight_layout()
plt.show()

# What we're learning from EDA

# At this point, start making a small EDA insights list in your notebook:
# eda_insights = [
#     "Month-to-month customers show higher churn.",
#     "Customers with shorter tenure tend to churn more.",
#     "Monthly charges appear related to churn.",
#     "Internet service type shows differences in churn.",
#     "Tech support availability may be related to churn.",
#     "Payment method shows differences in churn."
# ]

#Feature Engineering And Data Preprocessing
#creating a modeling dataset
df_model = df_clean.copy()
df_model = df_model.drop("customerID",axis=1)
df_model.shape

x = df_model.drop("Churn", axis=1)
y = df_model["Churn"]

x.shape
y.shape

#convert churn into ) and 1
y=y.map({
    "No":0,
    "Yes":1
})

y.value_counts()

#Identify categorical Column
categorical_columns = x.select_dtypes(
    include="object"
).columns

categorical_columns

numerical_columns = x.select_dtypes(
    include=["int64", "float64"]
).columns

numerical_columns

#One Hot Encoding:
#creating Transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)
#Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#fitting encoder
X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

print(X_train_encoded.shape)
print(X_test_encoded.shape)

#creating model
logistic_model = LogisticRegression(
    max_iter=10000,
    random_state=42
)
#trainig model
logistic_model.fit(X_train_encoded, y_train)
y_pred = logistic_model.predict(X_test_encoded)
y_pred[:20]

#creating small Data Frame
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

results.head(20)

#calculating Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Accuracy (%):", accuracy * 100)

#Generating Classification report
print(classification_report(y_test, y_pred))

#cunfusion matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Stay", "Churn"]
)

disp.plot()

plt.title("Logistic Regression Confusion Matrix")
plt.show()

#ROC and AUC
y_prob = logistic_model.predict_proba(X_test_encoded)[:, 1]

from sklearn.metrics import roc_auc_score

roc_auc = roc_auc_score(y_test, y_prob)

print("ROC-AUC:", roc_auc)

#Now we will compare logistic to tree based
#model creation:
dt_model = DecisionTreeClassifier(
    random_state=42
)

#Train
dt_model.fit(X_train_encoded, y_train)
#Predict
dt_pred = dt_model.predict(X_test_encoded)
#Evaluate
print(classification_report(y_test, dt_pred))

#calculate ROC and AUC
dt_prob = dt_model.predict_proba(X_test_encoded)[:, 1]

dt_auc = roc_auc_score(y_test, dt_prob)

print("Decision Tree ROC-AUC:", dt_auc)

#Random Forest
#creating model
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
#Train:
rf_model.fit(X_train_encoded, y_train)
#Predict:
rf_pred = rf_model.predict(X_test_encoded)
#classification Report:
print(classification_report(y_test, rf_pred))

#ROC and AUC
rf_prob = rf_model.predict_proba(X_test_encoded)[:, 1]

rf_auc = roc_auc_score(y_test, rf_prob)

print("Random Forest ROC-AUC:", rf_auc)

model_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    
    "Accuracy": [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred)
    ],
    
    "Precision": [
        precision_score(y_test, y_pred),
        precision_score(y_test, dt_pred),
        precision_score(y_test, rf_pred)
    ],
    
    "Recall": [
        recall_score(y_test, y_pred),
        recall_score(y_test, dt_pred),
        recall_score(y_test, rf_pred)
    ],
    
    "F1 Score": [
        f1_score(y_test, y_pred),
        f1_score(y_test, dt_pred),
        f1_score(y_test, rf_pred)
    ],
    
    "ROC-AUC": [
        roc_auc_score(y_test, y_prob),
        dt_auc,
        rf_auc
    ]
})

model_results

#XG BOOST
#create model
xgb_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    eval_metric="logloss"
)

#train
xgb_model.fit(
    X_train_encoded,
    y_train
)
#Make Prediction
xgb_pred = xgb_model.predict(X_test_encoded)

xgb_pred[:20]
#Class Report
print(classification_report(y_test, xgb_pred))

#ROC AUC
xgb_prob = xgb_model.predict_proba(
    X_test_encoded
)[:, 1]

xgb_auc = roc_auc_score(
    y_test,
    xgb_prob
)

print("XGBoost ROC-AUC:", xgb_auc)

#Calculate all XG BOOSt Metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

xgb_accuracy = accuracy_score(y_test, xgb_pred)
xgb_precision = precision_score(y_test, xgb_pred)
xgb_recall = recall_score(y_test, xgb_pred)
xgb_f1 = f1_score(y_test, xgb_pred)

print("XGBoost Results")
print("----------------")
print("Accuracy :", xgb_accuracy)
print("Precision:", xgb_precision)
print("Recall   :", xgb_recall)
print("F1 Score :", xgb_f1)
print("ROC-AUC  :", xgb_auc)

# Compare XGBoost with Logistic Regression 
comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "XGBoost"
    ],
    "Accuracy": [
        accuracy_score(y_test, y_pred),
        xgb_accuracy
    ],
    "Precision": [
        precision_score(y_test, y_pred),
        xgb_precision
    ],
    "Recall": [
        recall_score(y_test, y_pred),
        xgb_recall
    ],
    "F1 Score": [
        f1_score(y_test, y_pred),
        xgb_f1
    ],
    "ROC-AUC": [
        roc_auc_score(y_test, y_prob),
        xgb_auc
    ]
})

comparison.round(3)

#creating pipeline
final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])
final_pipeline.fit(X_train, y_train)

final_pred = final_pipeline.predict(X_test)

print(classification_report(y_test, final_pred))

#Save it
joblib.dump(
    final_pipeline,
     "predictor/model/customer_churn_model.pkl"
)

import os

print(os.path.exists("models/customer_churn_model.pkl"))

#Manual Customer Prediction:
test_customer = pd.DataFrame({
    "gender": ["Male"],
    "SeniorCitizen": [0],
    "Partner": ["No"],
    "Dependents": ["No"],
    "tenure": [2],
    "PhoneService": ["Yes"],
    "MultipleLines": ["No"],
    "InternetService": ["Fiber optic"],
    "OnlineSecurity": ["No"],
    "OnlineBackup": ["No"],
    "DeviceProtection": ["No"],
    "TechSupport": ["No"],
    "StreamingTV": ["Yes"],
    "StreamingMovies": ["Yes"],
    "Contract": ["Month-to-month"],
    "PaperlessBilling": ["Yes"],
    "PaymentMethod": ["Electronic check"],
    "MonthlyCharges": [90.00],
    "TotalCharges": [180.00]
})
#Making Prediction:
prediction = final_pipeline.predict(test_customer)

print(prediction)

#Churn Probability:
probability = final_pipeline.predict_proba(test_customer)

print(probability)

churn_probability = probability[0][1]

print("Churn Probability:", churn_probability)
print("Churn Probability (%):", churn_probability * 100)

#result
if prediction[0] == 1:
    print("🔴 Customer is likely to churn")
else:
    print("🟢 Customer is likely to stay")

print(f"Churn Probability: {churn_probability * 100:.2f}%")