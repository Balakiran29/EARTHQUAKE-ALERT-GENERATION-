from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
from . import views
from . import views as mainView
from Admins import views as admins
from Users import views as usr

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.index, name='index'),
    path('index/', mainView.index, name='index'),
    path("UserRegister/", mainView.UserRegister, name="UserRegister"),
    path("AdminLogin/", mainView.AdminLogin, name="AdminLogin"),
    path("UserLogin/", mainView.UserLogin, name="UserLogin"),


    
    path("UserRegisterActions/", usr.UserRegisterActions, name="UserRegisterActions"),
    path("UserLoginCheck/", usr.UserLoginCheck, name="UserLoginCheck"),
    path("UserHome/", usr.UserHome, name="UserHome"),
    path("UserLogout/", usr.UserLogout, name="UserLogout"),
    path('prediction/', usr.predict_alert, name='prediction'),
    path('training/', usr.train_model, name="training"),
    path('dataset/', usr.view_dataset, name="dataset"),


    path("AdminLoginCheck/", admins.AdminLoginCheck, name="AdminLoginCheck"),
    path("AdminHome/", admins.AdminHome, name="AdminHome"),
    path("ViewRegisteredUsers/", admins.ViewRegisteredUsers, name="ViewRegisteredUsers"),
    path("AdminActivaUsers/", admins.AdminActivaUsers, name="AdminActivaUsers"),
    path("DeleteUsers/", admins.DeleteUsers, name="DeleteUsers"),
    path("AdminLogout/", admins.AdminLogout, name="AdminLogout"),

] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
