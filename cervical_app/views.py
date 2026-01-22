from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login, logout, authenticate
from django.contrib import messages
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from .forms import ImageUploadForm, RegisterForm
from .models import Prediction

import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import json
import os
import base64
from io import BytesIO
import pickle
import timm
# ---------- Home / Index ----------
def index(request):
    return render(request, 'index.html')


# ---------- Signup ----------
def signup_view(request):
    if request.method == 'POST':
        email = request.POST.get('DUsername')
        password = request.POST.get('DPassword')
        conf_password = request.POST.get('confPw')

        if password != conf_password:
            messages.error(request, "Passwords do not match")
            return redirect('signup')

        if User.objects.filter(username=email).exists():
            messages.error(request, "User with this email already exists")
            return redirect('signup')

        User.objects.create_user(username=email, email=email, password=password)
        messages.success(request, "Account created successfully! Please login.")
        return redirect('signin')

    return render(request, 'signup.html')


# ---------- Signin ----------
def signin_view(request):
    if request.method == 'POST':
        email = request.POST.get('Username')
        password = request.POST.get('Password')

        user = authenticate(request, username=email, password=password)
        if user:
            login(request, user)
            messages.success(request, f"Welcome back, {email}!")
            return redirect('predict')
        else:
            messages.error(request, "Invalid email or password")
            return redirect('signin')

    return render(request, 'signin.html')


# ---------- Logout ----------
def logout_view(request):
    logout(request)
    messages.success(request, "Logged out successfully!")
    return redirect('signin')




# ✅ Define your CNN architecture (same as used during training)
class SimpleCervicalCNN(nn.Module):
    def __init__(self):
        super(SimpleCervicalCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 32 * 32, 128)
        self.fc2 = nn.Linear(128, 7)  # 7 classes

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 32 * 32)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def predict_view(request):
    if not request.user.is_authenticated:
        return redirect('signin')  # Ensure user must be logged in

    result = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            img_file = form.cleaned_data['image']

            try:
                model_dir = os.path.join("cervical_app", "saved_models", "densenet_cervical")
                model_path = os.path.join(model_dir, "model_weights.pth")
                class_file = os.path.join(model_dir, "class_names.json")

                with open(class_file, "r") as f:
                    class_labels = json.load(f)

                model = timm.create_model('densenet121', pretrained=False, num_classes=len(class_labels))

                state_dict = torch.load(model_path, map_location=torch.device('cpu'))
                model.load_state_dict(state_dict)
                model.eval()

                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                ])

                image = Image.open(img_file).convert("RGB")
                img_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(img_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, 1)

                predicted_class = class_labels[predicted_idx.item()]
                confidence_percent = confidence.item() * 100
                result = f"{predicted_class} ({confidence_percent:.2f}%)"

                Prediction.objects.create(
                    user=request.user,
                    image=img_file,
                    result=result
                )

                messages.success(request, f"Prediction successful! Result: {result}")

            except Exception as e:
                messages.error(request, f"Prediction failed: {e}")

    else:
        form = ImageUploadForm()

    return render(request, "predict.html", {
        "form": form,
        "result": result
    })





# existing imports...

# ---------- Textual Cervical Cancer Prediction ----------
@csrf_exempt
def predict_text_view(request):
    result = None
    if request.method == "POST":
        try:
            # Load the saved XGBoost model
            with open("saved_models/xgb_model.pkl", "rb") as file:
                model = pickle.load(file)

            # Collect data from the form
            fields = [
                "Age",
                "Number of sexual partners",
                "First sexual intercourse",
                "Num of pregnancies",
                "Smokes (years)",
                "Hormonal Contraceptives",
                "STDs (number)",
                "Dx:Cancer",
                "Dx:HPV"
            ]
            data = []
            for field in fields:
                value = request.POST.get(field, "0")
                data.append(float(value))

            # Convert to numpy and predict
            data = np.array(data).reshape(1, -1)
            prediction = model.predict(data)
            result = (
                " High Risk! Please consult a doctor immediately."
                if prediction[0] == 1
                else " Low Risk! You appear safe."
            )


        except Exception as e:
            result = f"Error: {e}"

    return render(request, "predict_text.html", {"result": result})

# ---------- 404 ----------
def page_not_found_view(request, exception):
    return render(request, '404.html')


@login_required
def history_view(request):
    """Display all predictions made by the logged-in user."""
    predictions = Prediction.objects.filter(user=request.user).order_by('-created_at')
    return render(request, "history.html", {"predictions": predictions})


@login_required
def delete_prediction(request, pk):
    """Delete a single prediction record."""
    prediction = get_object_or_404(Prediction, pk=pk, user=request.user)
    prediction.delete()
    messages.success(request, "Prediction deleted successfully.")
    return redirect('history')


@csrf_exempt
def predict_json_view(request):
    if request.method == "POST":
        try:
            data = json.loads(request.body)
            image_base64 = data.get('image')
            if not image_base64:
                return JsonResponse({'error': 'No image provided'}, status=400)

            # Decode base64 image
            image_data = base64.b64decode(image_base64)
            image = Image.open(BytesIO(image_data)).convert("RGB")

            # Load model and class labels
            model_dir = os.path.join("cervical_app", "saved_models", "densenet_cervical")
            model_path = os.path.join(model_dir, "model_weights.pth")
            class_file = os.path.join(model_dir, "class_names.json")

            with open(class_file, "r") as f:
                class_labels = json.load(f)

            model = timm.create_model('densenet121', pretrained=False, num_classes=len(class_labels))

            state_dict = torch.load(model_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            model.eval()

            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])

            img_tensor = transform(image).unsqueeze(0)

            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)

            predicted_class = class_labels[predicted_idx.item()]
            confidence_percent = confidence.item() * 100
            result = f"{predicted_class} ({confidence_percent:.2f}%)"

            return JsonResponse({'result': result})

        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)

    return JsonResponse({'error': 'Invalid request method'}, status=405)
