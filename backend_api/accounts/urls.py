from django.urls import path
from .views import RegisterView, VerifyOTPView, LoginView, ProfileView

urlpatterns = [
    path('register/', RegisterView.as_view()),
    path('verify/', VerifyOTPView.as_view()),
    path('login/', LoginView.as_view()),
    path('profile/', ProfileView.as_view()),
]