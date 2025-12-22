from django.urls import path
from . import views

app_name = "simulator"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/run", views.run_simulation, name="run_simulation"),
    path("api/preview", views.preview_network, name="preview_network"),
]