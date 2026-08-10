# Customer Churn Prediction

An end-to-end Machine Learning web application that predicts whether a
telecom customer is likely to churn. The project combines data analysis,
machine learning model comparison, Django deployment, and a live web
interface.

## 🚀 Live Demo

**Live Application:**
https://customer-churn-prediction-x6py.onrender.com/

## 📌 Project Overview

Customer churn prediction helps telecom companies identify customers who
may leave their service. This project analyzes customer demographic,
service, contract, and billing information and predicts the probability
of churn.

The application allows a user to enter customer details manually and
receive: - Churn prediction - Churn probability - Risk indication -
Input validation

## 🎯 Objectives

-   Analyze customer churn patterns using Exploratory Data Analysis
    (EDA)
-   Clean and preprocess the dataset
-   Compare multiple classification algorithms
-   Select the best-performing model
-   Save the trained ML pipeline
-   Build a Django web application around the model
-   Deploy the application online

## 🛠️ Technologies Used

### Data Analysis

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn

### Machine Learning

-   Scikit-learn
-   Logistic Regression
-   Decision Tree
-   Random Forest
-   XGBoost
-   Joblib

### Web Development

-   Django
-   HTML
-   CSS

### Deployment

-   GitHub
-   Render

## 📊 Dataset

The project uses the **Telco Customer Churn** dataset containing
customer demographic, service, contract, billing, and churn information.

## 🔄 Machine Learning Workflow

``` text
Dataset
   ↓
Data Cleaning
   ↓
Exploratory Data Analysis
   ↓
Feature Preprocessing
   ↓
One-Hot Encoding
   ↓
Train/Test Split
   ↓
Model Training
   ↓
Model Comparison
   ↓
Final Logistic Regression Pipeline
   ↓
Model Serialization
   ↓
Django Integration
   ↓
Live Deployment
```

## 🤖 Models Compared

1.  Logistic Regression
2.  Decision Tree
3.  Random Forest
4.  XGBoost

### Model Comparison

  -------------------------------------------------------------------------------
  Model              Accuracy    Precision       Recall     F1 Score      ROC-AUC
  -------------- ------------ ------------ ------------ ------------ ------------
  **Logistic        **80.6%**    **65.6%**    **56.1%**    **60.5%**        84.3%
  Regression**                                                       

  XGBoost               80.1%        65.3%        52.9%        58.5%    **84.4%**
  -------------------------------------------------------------------------------

### 🏆 Final Model

**Logistic Regression** was selected because it achieved better
accuracy, precision, recall, and F1-score on this project dataset.
XGBoost had a marginally higher ROC-AUC.

The final model is saved as a serialized scikit-learn pipeline and
loaded by the Django application.

## 🌐 Django Application

The web application provides a form for manually entering customer
information.

### Application Flow

``` text
Customer Input
      ↓
Django Form
      ↓
Pandas DataFrame
      ↓
Saved ML Pipeline
      ↓
Churn Prediction
      ↓
Churn Probability
      ↓
Result Display
```

### Example

``` text
Customer is likely to churn
Churn Probability: 78.38%
```

The probability is a model estimate, not a guarantee of actual customer
behavior.

## ✨ Key Features

-   Manual customer data input
-   ML-based churn prediction
-   Churn probability calculation
-   Churn/stay result indication
-   Input validation
-   Responsive web interface
-   Sticky navigation/header
-   Saved ML pipeline
-   Django backend
-   Online deployment

## 📁 Project Structure

``` text
customer-churn-prediction/
│
├── churn_project/
│   ├── manage.py
│   ├── train_model.py
│   ├── churn_project/
│   │   ├── settings.py
│   │   ├── urls.py
│   │   ├── asgi.py
│   │   └── wsgi.py
│   └── predictor/
│       ├── model/
│       │   └── customer_churn_model.pkl
│       ├── templates/
│       │   └── predictor/
│       │       └── index.html
│       ├── views.py
│       └── ...
│
├── data/
├── images/
├── notebooks/
├── .gitignore
├── README.md
└── requirements.txt
```

## 💻 Run the Project Locally

### 1. Clone the repository

``` bash
git clone https://github.com/suryapal123/customer-churn-prediction.git
cd customer-churn-prediction/churn_project
```

### 2. Create a virtual environment

``` bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

``` powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

``` bash
pip install -r requirements.txt
```

### 5. Run migrations

``` bash
python manage.py migrate
```

### 6. Start Django

``` bash
python manage.py runserver
```

Open:

``` text
http://127.0.0.1:8000/
```

## 🧪 Testing

The application was tested with: - High-risk customer input - Lower-risk
customer input - Invalid negative values - Live deployed predictions

The live application successfully returned predictions and validation
messages.

## 📈 Future Improvements

-   Add customer prediction history
-   Store predictions in a database
-   Add user authentication
-   Add an analytics dashboard
-   Add model explainability
-   Add feature importance visualizations
-   Improve probability calibration
-   Add automated model retraining
-   Add production monitoring

## 👨‍💻 Author

**Surya Pal**

MCA Student \| Python \| Data Analytics \| Machine Learning \| Django

## 🔗 Links

-   **Live Demo:** https://customer-churn-prediction-x6py.onrender.com/
-   **GitHub:** https://github.com/suryapal123/customer-churn-prediction

------------------------------------------------------------------------

⭐ If you find this project useful, consider giving the repository a
star.
