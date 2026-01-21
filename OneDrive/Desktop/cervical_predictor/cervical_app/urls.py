from django.urls import path
from . import views
from django.conf import settings
from django.conf.urls.static import static


urlpatterns = [
    path('', views.index, name='index'),
    path('signup/', views.signup_view, name='signup'),
    path('signin/', views.signin_view, name='signin'),
    path("logout/",   views.logout_view,   name="logout"),
    path("predict/", views.predict_view,  name="predict"),
    path("predict-text/", views.predict_text_view, name="predict_text"),
    path("history/", views.history_view, name="history"),
    path("delete-prediction/<int:pk>/", views.delete_prediction, name="delete_prediction"),
    path("predict-json/", views.predict_json_view, name="predict_json"),

] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
