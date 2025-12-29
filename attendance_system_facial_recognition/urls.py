"""attendance_system_facial_recognition URL Configuration

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/2.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from recognition import views
from django.contrib.auth import views as auth_views


urlpatterns = [
    path('admin/', admin.site.urls),

    path('', views.home, name='home'),
    path('dashboard/', views.dashboard, name='dashboard'),

    path('register/', views.register_employee, name='register-employee'),
    path('add-photos/', views.add_photos, name='add-photos'),
    path('train/', views.train, name='train'),

    path('mark_your_attendance/', views.mark_your_attendance, name='mark-your-attendance'),
    path('mark_your_attendance_out/', views.mark_your_attendance_out, name='mark-your-attendance-out'),

    path('view-attendance/', views.view_attendance_home, name='view-attendance-home'),
    path('view-attendance-date/', views.view_attendance_date, name='view-attendance-date'),
    path('view-attendance-employee/', views.view_attendance_employee, name='view-attendance-employee'),
    path('view-my-attendance/', views.view_my_attendance_employee_login, name='view-my-attendance-employee-login'),

    path('not-authorised/', views.not_authorised, name='not-authorised'),
    path('login/', auth_views.LoginView.as_view(template_name='recognition/login.html'), name='login'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),

]

