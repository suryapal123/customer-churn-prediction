from django.shortcuts import render
import pandas as pd
import joblib
import os


# Load trained ML pipeline
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "model",
    "customer_churn_model.pkl"
)

model = joblib.load(MODEL_PATH)


def home(request):

    prediction = None
    probability = None
    error = None

    if request.method == "POST":

        try:
            # -----------------------------
            # Get values from form
            # -----------------------------

            tenure = int(request.POST.get("tenure"))
            monthly_charges = float(request.POST.get("MonthlyCharges"))
            total_charges = float(request.POST.get("TotalCharges"))

            # -----------------------------
            # Validation
            # -----------------------------

            if tenure < 0:
                raise ValueError("Tenure cannot be negative.")

            if monthly_charges < 0:
                raise ValueError("Monthly charges cannot be negative.")

            if total_charges < 0:
                raise ValueError("Total charges cannot be negative.")

            # -----------------------------
            # Create customer data
            # -----------------------------

            data = {
                "gender": request.POST.get("gender"),
                "SeniorCitizen": int(
                    request.POST.get("SeniorCitizen")
                ),
                "Partner": request.POST.get("Partner"),
                "Dependents": request.POST.get("Dependents"),
                "tenure": tenure,
                "PhoneService": request.POST.get("PhoneService"),
                "MultipleLines": request.POST.get("MultipleLines"),
                "InternetService": request.POST.get("InternetService"),
                "OnlineSecurity": request.POST.get("OnlineSecurity"),
                "OnlineBackup": request.POST.get("OnlineBackup"),
                "DeviceProtection": request.POST.get("DeviceProtection"),
                "TechSupport": request.POST.get("TechSupport"),
                "StreamingTV": request.POST.get("StreamingTV"),
                "StreamingMovies": request.POST.get("StreamingMovies"),
                "Contract": request.POST.get("Contract"),
                "PaperlessBilling": request.POST.get("PaperlessBilling"),
                "PaymentMethod": request.POST.get("PaymentMethod"),
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }

            # -----------------------------
            # Convert to DataFrame
            # -----------------------------

            input_data = pd.DataFrame([data])

            # -----------------------------
            # Prediction
            # -----------------------------

            prediction_value = model.predict(input_data)[0]

            probability = (
                model.predict_proba(input_data)[0][1] * 100
            )

            # -----------------------------
            # Result
            # -----------------------------

            if prediction_value == 1:
                prediction = "Customer is likely to churn"
            else:
                prediction = "Customer is likely to stay"

        except ValueError as e:

            error = str(e)

        except Exception as e:

            error = "Unable to process the prediction. Please check your input values."

    return render(
        request,
        "predictor/index.html",
        {
            "prediction": prediction,
            "probability": probability,
            "error": error,
        }
    )