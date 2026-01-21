from django.contrib.auth.models import User
from django.db import models

class Prediction(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    image = models.ImageField(upload_to='uploads/')
    result = models.CharField(max_length=100)
    created_at = models.DateTimeField(auto_now_add=True)
