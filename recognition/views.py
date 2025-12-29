from itertools import count
from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.models import User

from .forms import usernameForm, DateForm, UsernameAndDateForm, DateForm_2
from users.models import Present, Time

import cv2
import dlib
import imutils
from imutils import face_utils
from imutils.video import VideoStream
import os
import time
import math
import pickle
import datetime
import numpy as np
import pandas as pd
import seaborn as sns

import face_recognition
from face_recognition.face_recognition_cli import image_files_in_folder

from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pandas.plotting import register_matplotlib_converters
from django_pandas.io import read_frame

# ============================
# GLOBAL RECOGNITION SETTINGS
# ============================

RECOGNITION_THRESHOLD = 0.55   # confidence threshold
REQUIRED_FRAMES = 3            # number of confirmations


mpl.use('Agg')

# =====================================================
# Utility functions
# =====================================================

def username_present(username):
    return User.objects.filter(username=username).exists()


def create_dataset(username):
    directory = f'face_recognition_data/training_dataset/{username}'
    os.makedirs(directory, exist_ok=True)

    detector = dlib.get_frontal_face_detector()
    vs = VideoStream(src=0).start()

    sampleNum = 0
    frame_count = 0

    while True:
        frame = vs.read()
        if frame is None:
            continue

        frame = imutils.resize(frame, width=640)   # 🔥 smaller frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)

        frame_count += 1
        if frame_count % 5 != 0:   # 🔥 capture every 5th frame
            cv2.imshow("Add Images", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        for face in faces:
            (x, y, w, h) = face_utils.rect_to_bb(face)
            face_img = frame[y:y+h, x:x+w]

            if face_img.size == 0:
                continue

            face_img = cv2.resize(face_img, (128, 128))
            sampleNum += 1
            cv2.imwrite(f"{directory}/{sampleNum}.jpg", face_img)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Add Images", frame)

        if cv2.waitKey(1) & 0xFF == ord('q') or sampleNum >= 80:  # 🔥 80 is enough
            break

    vs.stop()
    cv2.destroyAllWindows()




def predict(face, svc, threshold=0.7):
    try:
        locations = face_recognition.face_locations(face)
        encodings = face_recognition.face_encodings(face, locations)
        if not encodings:
            return [-1], 0
        prob = svc.predict_proba(encodings)[0]
        idx = np.argmax(prob)
        return ([idx], prob[idx]) if prob[idx] > threshold else ([-1], prob[idx])
    except:
        return [-1], 0


# ======================================
# LOW LIGHT IMPROVEMENT FUNCTION
# ======================================
def improve_low_light(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    merged = cv2.merge((l, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# =====================================================
# Views
# =====================================================

def home(request):
    return render(request, 'recognition/home.html')


@login_required
def dashboard(request):
    if request.user.is_superuser:
        return render(request, 'recognition/admin_dashboard.html')
    return render(request, 'recognition/employee_dashboard.html')

@login_required
def register_employee(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')

        if not username or not password:
            messages.warning(request, 'All fields are required')
            return redirect('register-employee')

        if User.objects.filter(username=username).exists():
            messages.warning(request, 'Username already exists')
            return redirect('register-employee')

        User.objects.create_user(
            username=username,
            password=password
        )

        messages.success(request, 'Employee registered successfully')
        return redirect('dashboard')

    return render(request, 'recognition/register_employee.html')




@login_required
def add_photos(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    if request.method == 'POST':
        form = usernameForm(request.POST)
        username = request.POST.get('username')

        if username_present(username):
            create_dataset(username)
            messages.success(request, 'Dataset created successfully.')
            return redirect('add-photos')
        else:
            messages.warning(request, 'User not found. Register employee first.')
            return redirect('dashboard')

    form = usernameForm()
    return render(request, 'recognition/add_photos.html', {'form': form})


@login_required
def train(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    training_dir = 'face_recognition_data/training_dataset'
    X, y = [], []

    for person in os.listdir(training_dir):
        person_dir = os.path.join(training_dir, person)
        if not os.path.isdir(person_dir):
            continue

        images = list(image_files_in_folder(person_dir))[:80]  # 🔥 limit images

        for img_path in images:
            image = cv2.imread(img_path)
            try:
                encoding = face_recognition.face_encodings(image)[0]
                X.append(encoding)
                y.append(person)
            except:
                os.remove(img_path)

    X = np.array(X)
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)

    np.save('face_recognition_data/classes.npy', encoder.classes_)

    model = KNeighborsClassifier(
        n_neighbors=3,
        weights='distance',
        algorithm='ball_tree'
    )

    model.fit(X, y_enc)

    with open('face_recognition_data/svc.sav', 'wb') as f:
        pickle.dump(model, f)

    messages.success(request, 'Training completed (FAST MODE)')
    return render(request, 'recognition/train.html')


@login_required
def view_attendance_home(request):
    total_emp = User.objects.count() - 1
    present_today = Present.objects.filter(
        date=datetime.date.today(), present=True
    ).count()

    return render(
        request,
        'recognition/view_attendance_home.html',
        {
            'total_num_of_emp': total_emp,
            'emp_present_today': present_today,
        },
    )


@login_required
def view_attendance_date(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    form = DateForm(request.POST or None)
    qs = None

    if request.method == 'POST' and form.is_valid():
        date = form.cleaned_data['date']
        present_qs = Present.objects.filter(date=date)
        time_qs = Time.objects.filter(date=date)

        if present_qs.exists():
            qs = present_qs
        else:
            messages.warning(request, 'No records found.')

    return render(
        request, 'recognition/view_attendance_date.html', {'form': form, 'qs': qs}
    )

@login_required
def mark_your_attendance(request):
    detector = dlib.get_frontal_face_detector()

    # Load face encodings
    with open("face_recognition_data/encodings.pickle", "rb") as f:
        data = pickle.load(f)

    present = {name: False for name in set(data["names"])}
    frame_count = {}

    REQUIRED_FRAMES = 5
    TOLERANCE = 0.45
    SKIP_FRAMES = 3   # FPS optimization

    vs = VideoStream(src=0).start()
    time.sleep(1.0)  # camera warm-up

    frame_id = 0
    faces = []

    while True:
        frame = vs.read()
        if frame is None:
            continue

        frame = imutils.resize(frame, width=600)

        # 🔥 LOW-LIGHT FIX (CLAHE)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(2.0, (8, 8))
        l = clahe.apply(l)
        frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame_id += 1

        # 🔥 FPS FIX: detect faces every N frames
        if frame_id % SKIP_FRAMES == 0:
            faces = detector(gray, 0)

        for face in faces:
            (x, y, w, h) = face_utils.rect_to_bb(face)
            face_img = rgb[y:y+h, x:x+w]

            if face_img.size == 0:
                continue

            encs = face_recognition.face_encodings(face_img)
            if not encs:
                continue

            enc = encs[0]
            matches = face_recognition.compare_faces(
                data["encodings"], enc, tolerance=TOLERANCE
            )

            name = "Unknown"

            if True in matches:
                matched_idxs = [i for i, m in enumerate(matches) if m]
                counts = {}

                for i in matched_idxs:
                    matched_name = data["names"][i]
                    counts[matched_name] = counts.get(matched_name, 0) + 1

                name = max(counts, key=counts.get)
                frame_count[name] = frame_count.get(name, 0) + 1

                if frame_count[name] >= REQUIRED_FRAMES:
                    present[name] = True

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.putText(frame, name, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        cv2.imshow("Mark Attendance (IN) - Press Q to Exit", frame)

        # 🔥 AUTO-STOP after success (optional but recommended)
        if any(present.values()):
            time.sleep(0.8)
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    vs.stop()
    cv2.destroyAllWindows()
    update_attendance_in_db_in(present)
    return redirect("home")



@login_required
def mark_your_attendance_out(request):
    detector = dlib.get_frontal_face_detector()

    # Load encodings
    with open("face_recognition_data/encodings.pickle", "rb") as f:
        data = pickle.load(f)

    present = {name: False for name in set(data["names"])}
    frame_count = {}

    REQUIRED_FRAMES = 5
    TOLERANCE = 0.45
    SKIP_FRAMES = 3   # FPS boost

    vs = VideoStream(src=0).start()
    time.sleep(1.0)  # camera warm-up

    frame_id = 0
    faces = []

    while True:
        frame = vs.read()
        if frame is None:
            continue

        frame = imutils.resize(frame, width=600)

        # 🔥 LOW-LIGHT FIX (CLAHE)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(2.0, (8, 8))
        l = clahe.apply(l)
        frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame_id += 1

        # 🔥 FPS FIX: detect faces every N frames
        if frame_id % SKIP_FRAMES == 0:
            faces = detector(gray, 0)

        for face in faces:
            (x, y, w, h) = face_utils.rect_to_bb(face)
            face_img = rgb[y:y+h, x:x+w]

            if face_img.size == 0:
                continue

            encs = face_recognition.face_encodings(face_img)
            if not encs:
                continue

            enc = encs[0]

            matches = face_recognition.compare_faces(
                data["encodings"], enc, tolerance=TOLERANCE
            )

            name = "Unknown"

            if True in matches:
                matched_idxs = [i for i, m in enumerate(matches) if m]
                counts = {}

                for i in matched_idxs:
                    matched_name = data["names"][i]
                    counts[matched_name] = counts.get(matched_name, 0) + 1

                name = max(counts, key=counts.get)
                frame_count[name] = frame_count.get(name, 0) + 1

                if frame_count[name] >= REQUIRED_FRAMES:
                    present[name] = True

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.putText(frame, name, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        cv2.imshow("Mark Attendance (OUT) - Press Q to Exit", frame)

        # 🔥 AUTO-STOP AFTER SUCCESS
        if any(present.values()):
            time.sleep(0.8)
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    vs.stop()
    cv2.destroyAllWindows()

    update_attendance_in_db_out(present)
    return redirect("home")




@login_required
def view_attendance_employee(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    form = UsernameAndDateForm(request.POST or None)
    qs = None

    if request.method == 'POST' and form.is_valid():
        username = form.cleaned_data['username']
        date_from = form.cleaned_data['date_from']
        date_to = form.cleaned_data['date_to']

        if not username_present(username):
            messages.warning(request, 'User not found.')
            return redirect('view-attendance-employee')

        user = User.objects.get(username=username)
        qs = Present.objects.filter(
            user=user, date__range=(date_from, date_to)
        ).order_by('-date')

    return render(
        request, 'recognition/view_attendance_employee.html', {'form': form, 'qs': qs}
    )


@login_required
def view_my_attendance_employee_login(request):
    if request.user.is_superuser:
        return redirect('not-authorised')

    form = DateForm_2(request.POST or None)
    qs = None

    if request.method == 'POST' and form.is_valid():
        date_from = form.cleaned_data['date_from']
        date_to = form.cleaned_data['date_to']
        qs = Present.objects.filter(
            user=request.user, date__range=(date_from, date_to)
        ).order_by('-date')

    return render(
        request,
        'recognition/view_my_attendance_employee_login.html',
        {'form': form, 'qs': qs},
    )


# =====================================================
# Attendance DB helpers (MISSING – NOW FIXED)
# =====================================================

def update_attendance_in_db_in(present):
    today = datetime.date.today()
    time_now = datetime.datetime.now()

    for username, is_present in present.items():
        if not is_present:
            continue

        try:
            user = User.objects.get(username=username)
        except User.DoesNotExist:
            continue

        obj, created = Present.objects.get_or_create(
            user=user,
            date=today,
            defaults={'present': True}
        )

        if not created:
            obj.present = True
            obj.save(update_fields=['present'])

        Time.objects.create(
            user=user,
            date=today,
            time=time_now,
            out=False
        )


def update_attendance_in_db_out(present):
    today = datetime.date.today()
    time_now = datetime.datetime.now()

    for username, is_present in present.items():
        if not is_present:
            continue

        try:
            user = User.objects.get(username=username)
        except User.DoesNotExist:
            continue

        Time.objects.create(
            user=user,
            date=today,
            time=time_now,
            out=True
        )




# =====================================================
# Views
# =====================================================

def home(request):
    return render(request, 'recognition/home.html')


@login_required
def dashboard(request):
    if request.user.is_superuser:
        return render(request, 'recognition/admin_dashboard.html')
    return render(request, 'recognition/employee_dashboard.html')


@login_required
def add_photos(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    if request.method == 'POST':
        form = usernameForm(request.POST)
        username = request.POST.get('username')

        if username_present(username):
            create_dataset(username)
            messages.success(request, 'Dataset created successfully.')
            return redirect('add-photos')
        else:
            messages.warning(request, 'User not found. Register employee first.')
            return redirect('dashboard')

    form = usernameForm()
    return render(request, 'recognition/add_photos.html', {'form': form})


@login_required
def train(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    dataset_dir = 'face_recognition_data/training_dataset'
    encodings = []
    names = []

    for person in os.listdir(dataset_dir):
        person_dir = os.path.join(dataset_dir, person)
        if not os.path.isdir(person_dir):
            continue

        for img_path in image_files_in_folder(person_dir):
            image = cv2.imread(img_path)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb)

            if len(boxes) != 1:
                continue

            encoding = face_recognition.face_encodings(rgb, boxes)[0]
            encodings.append(encoding)
            names.append(person)

    data = {"encodings": encodings, "names": names}

    with open("face_recognition_data/encodings.pickle", "wb") as f:
        pickle.dump(data, f)

    messages.success(request, "Training completed successfully")
    return redirect('dashboard')




@login_required
def view_attendance_home(request):
    total_emp = User.objects.count() - 1
    present_today = Present.objects.filter(
        date=datetime.date.today(), present=True
    ).count()

    return render(
        request,
        'recognition/view_attendance_home.html',
        {
            'total_num_of_emp': total_emp,
            'emp_present_today': present_today,
        },
    )


@login_required
def view_attendance_date(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    form = DateForm(request.POST or None)
    qs = None

    if request.method == 'POST' and form.is_valid():
        date = form.cleaned_data['date']
        present_qs = Present.objects.filter(date=date)
        time_qs = Time.objects.filter(date=date)

        if present_qs.exists():
            qs = present_qs
        else:
            messages.warning(request, 'No records found.')

    return render(
        request, 'recognition/view_attendance_date.html', {'form': form, 'qs': qs}
    )



@login_required
def view_attendance_employee(request):
    if not request.user.is_superuser:
        return redirect('not-authorised')

    form = UsernameAndDateForm(request.POST or None)
    qs = None

    if request.method == 'POST' and form.is_valid():
        username = form.cleaned_data['username']
        date_from = form.cleaned_data['date_from']
        date_to = form.cleaned_data['date_to']

        if not username_present(username):
            messages.warning(request, 'User not found.')
            return redirect('view-attendance-employee')

        user = User.objects.get(username=username)
        qs = Present.objects.filter(
            user=user, date__range=(date_from, date_to)
        ).order_by('-date')

    return render(
        request, 'recognition/view_attendance_employee.html', {'form': form, 'qs': qs}
    )


@login_required
def view_my_attendance_employee_login(request):
    if request.user.is_superuser:
        return redirect('not-authorised')

    form = DateForm_2(request.POST or None)
    qs = None

    if request.method == 'POST' and form.is_valid():
        date_from = form.cleaned_data['date_from']
        date_to = form.cleaned_data['date_to']
        qs = Present.objects.filter(
            user=request.user, date__range=(date_from, date_to)
        ).order_by('-date')

    return render(
        request,
        'recognition/view_my_attendance_employee_login.html',
        {'form': form, 'qs': qs},
    )


@login_required
def not_authorised(request):
    return render(request, 'recognition/not_authorised.html')
