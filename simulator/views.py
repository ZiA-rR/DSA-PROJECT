from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from .simulation import SIRSimulation


def index(request):
    """Renders the main dashboard."""
    return render(request, "simulator/index.html")


@require_http_methods(["GET"])
def run_simulation(request):
    """Runs the SIR engine and returns graph data for the 3D viewer."""
    try:
        pop = int(request.GET.get("population", 200))
        initial_infected = int(request.GET.get("initial_infected", 5))
        infection_prob = float(request.GET.get("infection_prob", 0.3))
        recovery_prob = float(request.GET.get("recovery_prob", 0.1))
    except ValueError:
        return JsonResponse({"error": "Invalid parameters"}, status=400)

    sim = SIRSimulation(
        n=max(pop, initial_infected + 1),
        initial_infected=initial_infected,
        infection_prob=infection_prob,
        recovery_prob=recovery_prob,
    )
    graph, history = sim.run()
    return JsonResponse({"graph": graph, "history": history})