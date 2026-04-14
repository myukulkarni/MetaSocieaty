from django.urls import path
from .views import (
    run_simulation,
    advisor_policy,
    town_analytics,
    analytics_summary,
    dashboard_alerts,
    recent_simulations,
    save_simulation_report,
    export_simulation_report,
    list_simulation_reports,
)

urlpatterns = [
    path('advisor/policy/', advisor_policy),
    path('simulate/', run_simulation),
    path('simulate/save-report/', save_simulation_report),
    path('analytics/', town_analytics),
    path('analytics/summary/', analytics_summary),
    path('alerts/', dashboard_alerts),
    path('reports/recent/', recent_simulations),
    path('reports/', list_simulation_reports),
    path('reports/<str:report_id>/export/', export_simulation_report),
]