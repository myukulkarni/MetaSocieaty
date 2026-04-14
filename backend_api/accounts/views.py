from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework_simplejwt.authentication import JWTAuthentication
from .models import User, OTP
from .serializers import RegisterSerializer
from django.core.mail import send_mail
from rest_framework_simplejwt.tokens import RefreshToken

# 🔹 REGISTER
class RegisterView(APIView):
    def post(self, request):
        serializer = RegisterSerializer(data=request.data)
        
        if serializer.is_valid():
            user = serializer.save()

            otp = OTP.generate_otp()
            OTP.objects.create(user=user, otp=otp)

            try:
                send_mail(
                    'Verify your account',
                    f'Your OTP is {otp}',
                    'your_email@gmail.com',
                    [user.email],
                    fail_silently=False,
                )
                print("✅ Email sent successfully")

            except Exception as e:
                print("❌ Email failed:", str(e))
                return Response({"error": str(e)}, status=500)

            return Response({"message": "User created. Check email for OTP"})
        
        return Response(serializer.errors, status=400)


# 🔹 VERIFY OTP
class VerifyOTPView(APIView):
    def post(self, request):
        email = request.data.get("email")
        otp = request.data.get("otp")

        user = User.objects.filter(email=email).first()

        if not user:
            return Response({"error": "User not found"}, status=404)

        otp_obj = OTP.objects.filter(user=user, otp=otp).last()

        if otp_obj:
            user.is_active = True
            user.is_verified = True
            user.save()

            return Response({"message": "Account verified"})
        
        return Response({"error": "Invalid OTP"}, status=400)


# 🔹 LOGIN
class LoginView(APIView):
    def post(self, request):
        email = request.data.get("email")
        password = request.data.get("password")

        user = User.objects.filter(email=email).first()

        if user and user.check_password(password):
            if not user.is_verified:
                return Response({"error": "Verify your email first"}, status=403)

            refresh = RefreshToken.for_user(user)

            return Response({
                "access": str(refresh.access_token),
                "refresh": str(refresh)
            })

        return Response({"error": "Invalid credentials"}, status=401)


class ProfileView(APIView):
    authentication_classes = [JWTAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request):
        user = request.user
        return Response({
            "username": user.username,
            "email": user.email,
            "role": user.role,
            "department": user.department,
            "employee_id": user.employee_id,
            "location": user.location,
            "is_verified": user.is_verified,
        }, status=status.HTTP_200_OK)