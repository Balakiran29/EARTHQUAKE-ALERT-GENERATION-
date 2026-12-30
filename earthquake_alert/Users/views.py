from django.shortcuts import render, redirect
from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from django.contrib import messages
from django.contrib.auth.hashers import make_password, check_password

def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            # Hash the password before saving
            user = form.save(commit=False)
            user.password = make_password(form.cleaned_data['password'])
            user.save()
            messages.success(request, "You have been successfully registered. To login, wait until the Admin approves your account.")
            return redirect('UserRegisterActions')
        else:
            # Display specific validation errors
            for field, errors in form.errors.items():
                for error in errors:
                    if field == 'email':
                        messages.error(request, f'Email Error: {error}')
                    elif field == 'mobile':
                        messages.error(request, f'Mobile Error: {error}')
                    elif field == 'loginid':
                        messages.error(request, f'Login ID Error: {error}')
                    else:
                        messages.error(request, f'{field.title()}: {error}')
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print(f'Login attempt - LoginID: {loginid}')
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid)
            print(f'User found - Status: {check.status}, Password hash length: {len(check.password)}')
            # Verify the hashed password
            if check_password(pswd, check.password):
                status = check.status
                print(f'Password verified - Status: {status}')
                if status == "activated":
                    request.session['id'] = check.id
                    request.session['loggeduser'] = check.Username
                    request.session['loginid'] = loginid
                    request.session['email'] = check.email
                    print(f"Login successful - User ID: {check.id}, Status: {status}")
                    return render(request, 'users/UserHome.html', {})
                else:
                    print(f'Account not activated - Status: {status}')
                    messages.warning(request, 'Your Account Not yet activated')
                    return render(request, 'UserLogin.html')
            else:
                print('Password verification failed')
                messages.warning(request, 'Invalid Login ID Or Password')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print(f'Exception occurred: {str(e)}')
            messages.warning(request, 'Invalid Login ID Or Password')
    return render(request, 'UserLogin.html', {})

def UserHome(request):
    if 'id' not in request.session:
        messages.warning(request, 'Please login to access the dashboard')
        return redirect('UserLogin')
    return render(request, 'users/UserHome.html', {})

def UserLogout(request):
    request.session.flush()
    messages.success(request, 'You have been successfully logged out')
    return redirect('UserLogin')
    
#########Dataset ##############
import pandas as pd
from django.shortcuts import render


def view_dataset(request):

    # Load dataset
    data = pd.read_csv("media/earthquake_alert_balanced_dataset.csv")

    # Convert dataframe to list
    dataset = data.values.tolist()

    # Column names
    columns = data.columns

    context = {
        "dataset": dataset,
        "columns": columns
    }

    return render(request, "users/dataset.html", context)


######## Training #############
import pandas as pd
import pickle
import os

from django.shortcuts import render

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize
import json

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


def train_model(request):

    message = ""
    algorithms = []
    best = ""
    best_name = ""
    os.makedirs("models", exist_ok=True)

    if request.method == "POST":

        # Load dataset
        data = pd.read_csv("media/earthquake_alert_balanced_dataset.csv")
        total_rows = len(data)

        # Handle missing values
        data = data.fillna(data.mean(numeric_only=True))

        # Encode alert column
        le = LabelEncoder()
        data["alert"] = le.fit_transform(data["alert"])

        # Features and target
        X = data.drop("alert", axis=1)
        y = data["alert"]

        # Train test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Algorithms
       
        xgb = XGBClassifier(eval_metric="mlogloss")
        cat = CatBoostClassifier(verbose=0)

        # Train models
        xgb.fit(X_train, y_train)
        cat.fit(X_train, y_train)

        # Predictions
        xgb_pred = xgb.predict(X_test)
        cat_pred = cat.predict(X_test)

        # Accuracy
       
        xgb_acc = accuracy_score(y_test, xgb_pred)
        cat_acc = accuracy_score(y_test, cat_pred)

        # Select best model
        best_model = xgb
        best_accuracy = xgb_acc
        best_name = "XGBoost"
        best_pred = xgb_pred

        if cat_acc > best_accuracy:
            best_model = cat
            best_accuracy = cat_acc
            best_name = "CatBoost"
            best_pred = cat_pred

        # Save model
        pickle.dump(best_model, open("models/earthquake_model.pkl", "wb"))
        pickle.dump(le, open("models/label_encoder.pkl", "wb"))

        message = f"Training Completed! Best Accuracy: {best_accuracy:.2%}"
        algorithms = [
            {"name": "XGBoost", "accuracy": xgb_acc * 100},
            {"name": "CatBoost", "accuracy": cat_acc * 100}
        ]

        # Generate performance metrics for best model
        # Confusion Matrix
        cm = confusion_matrix(y_test, best_pred)
        cm_list = cm.tolist()
        
        # Get unique classes
        n_classes = len(le.classes_)
        classes = le.classes_.tolist()
        
        # ROC Curve data for XGBoost (always show XGBoost ROC)
        roc_data_xgb = {}
        try:
            if n_classes == 2:
                # Binary classification
                y_score_xgb = xgb.predict_proba(X_test)[:, 1]
                fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_score_xgb)
                roc_auc_xgb = auc(fpr_xgb, tpr_xgb)
                roc_data_xgb = {
                    'fpr': fpr_xgb.tolist(),
                    'tpr': tpr_xgb.tolist(),
                    'auc': float(roc_auc_xgb)
                }
            else:
                # Multi-class classification
                y_test_bin = label_binarize(y_test, classes=range(n_classes))
                y_score_xgb = xgb.predict_proba(X_test)
                
                fpr_dict = {}
                tpr_dict = {}
                auc_dict = {}
                
                for i in range(n_classes):
                    fpr_dict[i], tpr_dict[i], _ = roc_curve(y_test_bin[:, i], y_score_xgb[:, i])
                    auc_dict[i] = auc(fpr_dict[i], tpr_dict[i])
                
                # Compute micro-average ROC curve
                fpr_micro, tpr_micro, _ = roc_curve(y_test_bin.ravel(), y_score_xgb.ravel())
                auc_micro = auc(fpr_micro, tpr_micro)
                
                roc_data_xgb = {
                    'fpr': fpr_micro.tolist(),
                    'tpr': tpr_micro.tolist(),
                    'auc': float(auc_micro),
                    'n_classes': n_classes
                }
                
            print(f"ROC Data Generated - FPR length: {len(roc_data_xgb.get('fpr', []))}, TPR length: {len(roc_data_xgb.get('tpr', []))}, AUC: {roc_data_xgb.get('auc', 'N/A')}")
        except Exception as e:
            print(f"Error generating ROC data: {str(e)}")
            roc_data_xgb = {'fpr': [0, 1], 'tpr': [0, 1], 'auc': 0.5}
        
        # Calibration Curve
        y_prob = best_model.predict_proba(X_test)
        if n_classes == 2:
            # Binary classification
            prob_true, prob_pred = calibration_curve(y_test, y_prob[:, 1], n_bins=10)
            calibration_data = {
                'prob_true': prob_true.tolist(),
                'prob_pred': prob_pred.tolist()
            }
        else:
            # For multi-class, create binary problem: predicted class vs actual
            y_test_binary = (y_test == best_pred).astype(int)
            prob_true, prob_pred = calibration_curve(y_test_binary, y_prob.max(axis=1), n_bins=10, strategy='uniform')
            calibration_data = {
                'prob_true': prob_true.tolist(),
                'prob_pred': prob_pred.tolist()
            }

        context = {
            "message": message,
            "algorithms": algorithms,
            "best": best_name,
            "confusion_matrix": json.dumps(cm_list),
            "classes": json.dumps(classes),
            "roc_data_xgb": json.dumps(roc_data_xgb),
            "calibration_data": json.dumps(calibration_data)
        }
        
        return render(request, "users/training.html", context)

    return render(request, "users/training.html", {"message": message, "algorithms": algorithms, "best": best_name})



######### Prediction #############
import pickle
import numpy as np
from django.shortcuts import render

# Load model lazily
try:
    model = pickle.load(open("models/earthquake_model.pkl", "rb"))
    le = pickle.load(open("models/label_encoder.pkl", "rb"))
except FileNotFoundError:
    model = None
    le = None
    model_load_error = 'model not found please training the model first'
    

def predict_alert(request):

    if model is None or le is None:
        return render(request,"users/prediction.html",{"error": "Model not trained yet. Please train the model first."})

    if request.method == "POST":

        magnitude = float(request.POST.get("magnitude"))
        depth = float(request.POST.get("depth"))
        cdi = float(request.POST.get("cdi"))
        mmi = float(request.POST.get("mmi"))
        sig = float(request.POST.get("sig"))

        features = np.array([[magnitude, depth, cdi, mmi, sig]])

        prediction = model.predict(features)

        alert = le.inverse_transform(prediction)

        return render(request,"users/prediction.html",{"result":alert[0]})

    return render(request,"users/prediction.html")

