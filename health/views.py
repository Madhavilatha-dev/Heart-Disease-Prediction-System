from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect
import datetime

from sklearn.ensemble import GradientBoostingClassifier
from .models import *
from django.contrib.auth import authenticate, login, logout
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('darkgrid')

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from django.http import HttpResponse
# Create your views here.

def Home(request):
    return render(request,'carousel.html')

def Admin_Home(request):
    dis = Search_Data.objects.all()
    pat = Patient.objects.all()
    doc_count = 0
    feed = Feedback.objects.all()

    d = {'dis':dis.count(),'pat':pat.count(),'doc':doc_count,'feed':feed.count()}
    return render(request,'admin_home.html',d)

@login_required(login_url="login")
def assign_status(request,pid):
    messages.info(request, 'Doctor management is disabled.')
    return redirect('admin_home')


def About(request):
    return render(request,'about.html')

def Contact(request):
    return render(request,'contact.html')


def Gallery(request):
    return render(request,'gallery.html')


def Login_User(request):
    error = ""
    if request.method == "POST":
        u = request.POST['uname']
        p = request.POST['pwd']
        user = authenticate(username=u, password=p)
        sign = ""
        if user:
            try:
                sign = Patient.objects.get(user=user)
            except Patient.DoesNotExist:
                sign = None
            if sign:
                login(request, user)
                error = "pat1"
            else:
                login(request, user)
                error = "notmember"
        else:
            error="not"
    d = {'error': error}
    return render(request, 'login.html', d)

def Login_admin(request):
    error = ""
    if request.method == "POST":
        u = request.POST['uname']
        p = request.POST['pwd']
        user = authenticate(username=u, password=p)
        # authenticate() can return None when credentials are invalid
        if user is not None:
            if user.is_staff:
                login(request, user)
                error = "pat"
            else:
                # authenticated but not an admin/staff user
                error = "notstaff"
        else:
            # invalid credentials
            error = "invalid"
    d = {'error': error}
    return render(request, 'admin_login.html', d)

def Signup_User(request):
    error = ""
    if request.method == 'POST':
        f = request.POST['fname']
        l = request.POST['lname']
        u = request.POST['uname']
        e = request.POST['email']
        p = request.POST['pwd']
        d = request.POST['dob']
        con = request.POST['contact']
        add = request.POST['add']
        im = request.FILES['image']
        dat = datetime.date.today()
        user = User.objects.create_user(email=e, username=u, password=p, first_name=f,last_name=l)
        Patient.objects.create(user=user,contact=con,address=add,image=im,dob=d)
        error = "create"
    d = {'error':error}
    return render(request,'register.html',d)

def Logout(request):
    logout(request)
    return redirect('home')

@login_required(login_url="login")
def Change_Password(request):
    sign = 0
    user = User.objects.get(username=request.user.username)
    error = ""
    if not request.user.is_staff:
        try:
            sign = Patient.objects.get(user=user)
            if sign:
                error = "pat"
        except Patient.DoesNotExist:
            sign = None
    terror = ""
    if request.method=="POST":
        n = request.POST['pwd1']
        c = request.POST['pwd2']
        o = request.POST['pwd3']
        if c == n:
            u = User.objects.get(username__exact=request.user.username)
            u.set_password(n)
            u.save()
            terror = "yes"
        else:
            terror = "not"
    d = {'error':error,'terror':terror,'data':sign}
    return render(request,'change_password.html',d)


def preprocess_inputs(df, scaler):
    df = df.copy()
    # Split df into X and y
    y = df['target'].copy()
    X = df.drop('target', axis=1).copy()
    X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    return X, y


from .ml import predict as ml_predict


def prdict_heart_disease(list_data):
    """Predict using a previously trained artifact saved by the management command.

    If the artifact is missing, raise an informative error so the admin can run
    `python manage.py train_heart_model`.
    """
    try:
        accuracy, pred = ml_predict(list_data)
        return accuracy, pred
    except FileNotFoundError as e:
        # Surface a helpful HTTP response or raise so the caller can handle it.
        raise


def validate_input_list(list_data):
    """Validate `list_data` before sending it to the model.

    Expects list_data in the feature order saved by the training pipeline:
    ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']

    Returns (True, cleaned_list) on success or (False, error_message) on failure.
    """
    expected_len = 13
    if not isinstance(list_data, (list, tuple)):
        return False, "Input must be a list of feature values"
    if len(list_data) != expected_len:
        return False, f"Expected {expected_len} features, got {len(list_data)}"

    # Clinical bounds (broader than training-observed) to accept realistic values
    ranges = {
        'age': (18.0, 100.0),      # adult patients
        'sex': (0.0, 1.0),         # 0=male, 1=female
        'cp': (0.0, 3.0),          # chest pain type (categorical)
        'trestbps': (60.0, 250.0), # resting blood pressure (mm Hg)
        'chol': (100.0, 600.0),    # serum cholestrol (mg/dl)
        'fbs': (0.0, 1.0),         # fasting blood sugar > 120 mg/dl (binary)
        'restecg': (0.0, 2.0),     # resting ECG results (categorical)
        'thalach': (40.0, 220.0),  # max heart rate achieved
        'exang': (0.0, 1.0),       # exercise induced angina (binary)
        'oldpeak': (0.0, 10.0),    # ST depression
        'slope': (0.0, 2.0),       # slope of peak exercise ST segment
        'ca': (0.0, 4.0),          # number of major vessels
        'thal': (0.0, 3.0),        # thalassemia (categorical)
    }

    feature_names = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
    cleaned = []
    for i, val in enumerate(list_data):
        name = feature_names[i]
        try:
            # allow numeric strings, cast to float
            v = float(val)
        except Exception:
            return False, f"Feature '{name}' must be numeric (received '{val}')"

        lo, hi = ranges[name]
        if v < lo or v > hi:
            return False, f"Feature '{name}' out of expected range [{lo}, {hi}] (received {v})"
        # For integer-valued categorical features, cast to int
        if name in ('sex','cp','fbs','restecg','exang','slope','ca','thal'):
            cleaned.append(int(v))
        else:
            cleaned.append(v)

    return True, cleaned


def parse_and_validate_form(post_data):
    """Parse form `post_data` and validate all fields, returning all errors.

    Returns (is_valid, cleaned_list, errors_list).
    """
    feature_names = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
    # Clinical bounds (broader than training-observed) to accept realistic values
    ranges = {
        'age': (18.0, 100.0),
        'sex': (0.0, 1.0),
        'cp': (0.0, 3.0),
        'trestbps': (60.0, 250.0),
        'chol': (100.0, 600.0),
        'fbs': (0.0, 1.0),
        'restecg': (0.0, 2.0),
        'thalach': (40.0, 220.0),
        'exang': (0.0, 1.0),
        'oldpeak': (0.0, 10.0),
        'slope': (0.0, 2.0),
        'ca': (0.0, 4.0),
        'thal': (0.0, 3.0),
    }

    cleaned = []
    errors = []
    for name in feature_names:
        raw = post_data.get(name)
        if raw is None:
            errors.append(f"Missing field: {name}")
            cleaned.append(None)
            continue

        # special handling for sex: accept 'Male'/'Female' or numeric
        if name == 'sex':
            v = raw.strip()
            if v.lower() in ('male', 'm'):
                num = 0
            elif v.lower() in ('female', 'f'):
                num = 1
            else:
                # try numeric
                try:
                    num = int(float(v))
                except Exception:
                    errors.append("Invalid value for sex; expected Male/Female or 0/1")
                    cleaned.append(None)
                    continue
            lo, hi = ranges['sex']
            if num < lo or num > hi:
                errors.append(f"sex out of range [{int(lo)}, {int(hi)}]: received {num}")
                cleaned.append(None)
                continue
            cleaned.append(int(num))
            continue

        # other fields: numeric expected
        try:
            num = float(raw)
        except Exception:
            errors.append(f"Field '{name}' must be numeric (received '{raw}')")
            cleaned.append(None)
            continue

        lo, hi = ranges[name]
        if num < lo or num > hi:
            errors.append(f"Field '{name}' out of expected range [{lo}, {hi}]: received {num}")
            cleaned.append(None)
            continue

        # cast categorical-like features to int
        if name in ('cp','fbs','restecg','exang','slope','ca','thal'):
            cleaned.append(int(num))
        else:
            cleaned.append(float(num))

    is_valid = len([e for e in errors if e]) == 0
    return is_valid, cleaned, errors

@login_required(login_url="login")

@login_required(login_url="login")
def add_heartdetail(request):
    if request.method == "POST":
        # Parse and validate all form fields; collect all errors
        is_valid, cleaned_list, errors = parse_and_validate_form(request.POST)
        if not is_valid:
            # return errors list to template (do not duplicate via messages)
            return render(request, 'add_heartdetail.html', {'errors': errors})

        # validated list — call prediction
        accuracy, pred = prdict_heart_disease(cleaned_list)
        patient = Patient.objects.get(user=request.user)
        Search_Data.objects.create(patient=patient, prediction_accuracy=accuracy, result=pred, values_list=cleaned_list)
        rem = int(pred)
        print("Result = ", rem)
        if pred == 0:
            pred_msg = "<span style='color:green'>You are healthy</span>"
        else:
            pred_msg = "<span style='color:red'>You are Unhealthy, Need to Checkup.</span>"
        return redirect('predict_desease', str(rem), f"{accuracy:.2f}")
    return render(request, 'add_heartdetail.html')

@login_required(login_url="login")
def predict_desease(request, pred, accuracy):
    doctor = []
    d = {'pred': pred, 'accuracy':accuracy, 'doctor':doctor}
    return render(request, 'predict_disease.html', d)

@login_required(login_url="login")
def view_search_pat(request):
    try:
        doc = Patient.objects.get(user=request.user)
        data = Search_Data.objects.filter(patient=doc).order_by('-id')
    except Patient.DoesNotExist:
        data = Search_Data.objects.all().order_by('-id')
    return render(request,'view_search_pat.html',{'data':data})

@login_required(login_url="login")
def delete_doctor(request,pid):
    return redirect('admin_home')

@login_required(login_url="login")
def delete_feedback(request,pid):
    doc = Feedback.objects.get(id=pid)
    doc.delete()
    return redirect('view_feedback')

@login_required(login_url="login")
def delete_patient(request,pid):
    doc = Patient.objects.get(id=pid)
    doc.delete()
    return redirect('view_patient')

@login_required(login_url="login")
def delete_searched(request,pid):
    doc = Search_Data.objects.get(id=pid)
    doc.delete()
    return redirect('view_search_pat')

@login_required(login_url="login")

@login_required(login_url="login")
def View_Patient(request):
    patient = Patient.objects.all()
    d = {'patient':patient}
    return render(request,'view_patient.html',d)

@login_required(login_url="login")
def View_Feedback(request):
    dis = Feedback.objects.all()
    d = {'dis':dis}
    return render(request,'view_feedback.html',d)

@login_required(login_url="login")
def View_My_Detail(request):
    terror = ""
    user = User.objects.get(id=request.user.id)
    error = ""
    try:
        sign = Patient.objects.get(user=user)
        error = "pat"
    except Patient.DoesNotExist:
        sign = None
    d = {'error': error,'pro':sign}
    return render(request,'profile_doctor.html',d)

@login_required(login_url="login")

@login_required(login_url="login")
def Edit_My_deatail(request):
    terror = ""
    print("Hii welvome")
    user = User.objects.get(id=request.user.id)
    error = ""
    # type = Type.objects.all()
    try:
        sign = Patient.objects.get(user=user)
        error = "pat"
    except Patient.DoesNotExist:
        return redirect('home')
    if request.method == 'POST':
        f = request.POST['fname']
        l = request.POST['lname']
        e = request.POST['email']
        con = request.POST['contact']
        add = request.POST['add']
        try:
            im = request.FILES['image']
            sign.image = im
            sign.save()
        except:
            pass
        to1 = datetime.date.today()
        sign.user.first_name = f
        sign.user.last_name = l
        sign.user.email = e
        sign.contact = con
        if error != "pat":
            cat = request.POST['type']
            sign.category = cat
            sign.save()
        sign.address = add
        sign.user.save()
        sign.save()
        terror = "create"
    d = {'error':error,'terror':terror,'doc':sign}
    return render(request,'edit_profile.html',d)

@login_required(login_url='login')
def sent_feedback(request):
    terror = None
    if request.method == "POST":
        username = request.POST['uname']
        message = request.POST['msg']
        username = User.objects.get(username=username)
        Feedback.objects.create(user=username, messages=message)
        terror = "create"
    return render(request, 'sent_feedback.html',{'terror':terror})
