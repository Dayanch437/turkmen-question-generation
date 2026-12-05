from django.urls import path
from . import views

app_name = "generator"

urlpatterns = [
    path("", views.home, name="home"),
    path("sets/", views.question_set_list, name="set_list"),
    path("sets/<int:pk>/", views.question_set_detail, name="set_detail"),
    path("sets/<int:pk>/delete/", views.question_set_delete, name="set_delete"),
    path("sets/<int:pk>/quiz/", views.quiz_mode, name="quiz_mode"),
    path("sets/<int:pk>/export/<str:fmt>/", views.export_set, name="export_set"),
    path("questions/<int:pk>/toggle/", views.toggle_question, name="toggle_question"),
    path("questions/<int:pk>/edit/", views.edit_question, name="edit_question"),
    path("evaluation/", views.evaluation_dashboard, name="evaluation"),
    path("settings/", views.api_settings, name="settings"),
]
