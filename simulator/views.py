"""
================================================================================
DJANGO VIEWS FOR SEIR DISEASE SIMULATION
================================================================================

This module provides the web interface for the epidemic simulation, including:
- Main dashboard view with interactive 3D visualization
- REST API endpoint for running simulations with various parameters
- Support for multiple network types, SEIR model, and advanced features

API Endpoints:
1. GET / - Main simulation dashboard
2. GET /api/run - Execute simulation with parameters

================================================================================
"""

from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from .simulation import SEIRSimulation, generate_preview_network


def index(request):
    """
    Render the main simulation dashboard.
    
    The dashboard includes:
    - 3D force-directed graph visualization (Three.js + 3D Force Graph)
    - Real-time epidemic statistics panel
    - Parameter controls for simulation configuration
    - Epidemic curve chart (Chart.js)
    - Playback controls for animation
    
    Returns:
        HttpResponse: Rendered index.html template
    """
    return render(request, "simulator/index.html")


@require_http_methods(["GET"])
def preview_network(request):
    """
    Generate a network preview without running the full simulation.
    
    This lightweight endpoint returns just the network structure for
    real-time visualization updates when users adjust parameters.
    
    PARAMETERS:
    - population (int): Total population size. Default: 500
    - network_type (str): Network model type. Default: "barabasi_albert"
    - network_density (float): Controls edge density. Default: 2
    - rewire_prob (float): Rewiring probability for Watts-Strogatz. Default: 0.1
    
    Returns:
        JsonResponse: {
            "graph": {nodes, links},
            "statistics": {...network stats...}
        }
    """
    try:
        # Parse parameters
        population = int(request.GET.get("population", 500))
        network_type = request.GET.get("network_type", "barabasi_albert")
        network_density = float(request.GET.get("network_density", 2))
        
        # Network-specific parameters
        # IMPORTANT: Normalize density so all networks produce comparable avg_degree
        # Target: avg_degree ≈ 2 * network_density for fair comparison
        network_kwargs = {}
        if network_type == "barabasi_albert":
            # BA: avg_degree ≈ 2*m, so m = density gives avg_degree ≈ 2*density
            network_kwargs["m"] = int(network_density)
        elif network_type == "erdos_renyi":
            # ER: avg_degree ≈ (n-1)*p, so p = 2*density/(n-1) gives avg_degree ≈ 2*density
            # This ensures ER has comparable connectivity to BA and WS
            target_avg_degree = network_density * 2
            network_kwargs["p"] = min(1.0, target_avg_degree / (population - 1))
        elif network_type == "watts_strogatz":
            # WS: avg_degree = k exactly, so k = 2*density gives avg_degree = 2*density
            network_kwargs["k"] = int(network_density * 2)
            network_kwargs["rewire_prob"] = float(request.GET.get("rewire_prob", 0.1))
        
    except (ValueError, TypeError) as e:
        return JsonResponse({"error": f"Invalid parameters: {str(e)}"}, status=400)
    
    # Validate
    if population < 10:
        return JsonResponse({"error": "Population must be at least 10"}, status=400)
    
    # Limit population for preview to keep it responsive
    population = min(population, 2000)
    
    try:
        result = generate_preview_network(
            n=population,
            network_type=network_type,
            **network_kwargs
        )
        return JsonResponse(result)
        
    except Exception as e:
        return JsonResponse({"error": f"Preview error: {str(e)}"}, status=500)


@require_http_methods(["GET"])
def run_simulation(request):
    """
    Execute SEIR epidemic simulation and return results as JSON.
    
    This endpoint accepts numerous parameters to configure the simulation:
    
    POPULATION PARAMETERS:
    - population (int): Total population size. Default: 500
    - initial_infected (int): Patient zero count. Default: 5
    
    NETWORK PARAMETERS:
    - network_type (str): Network model type
        Options: "barabasi_albert", "erdos_renyi", "watts_strogatz"
        Default: "barabasi_albert"
    - network_density (float): Controls edge density. Default: 2
    
    EPIDEMIOLOGICAL PARAMETERS:
    - infection_prob (float): Transmission probability per contact. Default: 0.3
    - recovery_prob (float): Recovery probability per day. Default: 0.1
    - incubation_prob (float): E->I transition probability. Default: 0.2
    - mortality_rate (float): Infection fatality rate. Default: 0.01
    
    INTERVENTION PARAMETERS:
    - vaccination_rate (float): Fraction of population vaccinated. Default: 0.0
    - vaccine_effectiveness (float): Vaccine protection level. Default: 0.9
    - quarantine_enabled (bool): Enable quarantine mechanics. Default: false
    
    SIMULATION PARAMETERS:
    - max_steps (int): Maximum simulation duration. Default: 150
    
    Returns:
        JsonResponse: {
            "graph": {nodes, links},
            "history": [...time series data...],
            "statistics": {...summary stats...}
        }
    """
    try:
        # =====================================================================
        # Parse Population Parameters
        # =====================================================================
        population = int(request.GET.get("population", 500))
        initial_infected = int(request.GET.get("initial_infected", 5))
        
        # =====================================================================
        # Parse Network Parameters
        # =====================================================================
        network_type = request.GET.get("network_type", "barabasi_albert")
        network_density = float(request.GET.get("network_density", 2))
        
        # Network-specific parameters
        # IMPORTANT: Normalize density so all networks produce comparable avg_degree
        # Target: avg_degree ≈ 2 * network_density for fair comparison
        network_kwargs = {}
        if network_type == "barabasi_albert":
            # BA: avg_degree ≈ 2*m, so m = density gives avg_degree ≈ 2*density
            network_kwargs["m"] = int(network_density)
        elif network_type == "erdos_renyi":
            # ER: avg_degree ≈ (n-1)*p, so p = 2*density/(n-1) gives avg_degree ≈ 2*density
            # This ensures ER has comparable connectivity to BA and WS
            target_avg_degree = network_density * 2
            network_kwargs["p"] = min(1.0, target_avg_degree / (population - 1))
        elif network_type == "watts_strogatz":
            # WS: avg_degree = k exactly, so k = 2*density gives avg_degree = 2*density
            network_kwargs["k"] = int(network_density * 2)
            network_kwargs["rewire_prob"] = float(request.GET.get("rewire_prob", 0.1))
        
        # =====================================================================
        # Parse Epidemiological Parameters
        # =====================================================================
        infection_prob = float(request.GET.get("infection_prob", 0.3))
        recovery_prob = float(request.GET.get("recovery_prob", 0.1))
        incubation_prob = float(request.GET.get("incubation_prob", 0.2))
        mortality_rate = float(request.GET.get("mortality_rate", 0.01))
        
        # =====================================================================
        # Parse Intervention Parameters
        # =====================================================================
        vaccination_rate = float(request.GET.get("vaccination_rate", 0.0))
        vaccine_effectiveness = float(request.GET.get("vaccine_effectiveness", 0.9))
        quarantine_enabled = request.GET.get("quarantine_enabled", "false").lower() == "true"
        quarantine_effectiveness = float(request.GET.get("quarantine_effectiveness", 0.7))
        
        # =====================================================================
        # Parse Simulation Parameters
        # =====================================================================
        max_steps = int(request.GET.get("max_steps", 150))
        
    except (ValueError, TypeError) as e:
        return JsonResponse({
            "error": f"Invalid parameters: {str(e)}"
        }, status=400)
    
    # =========================================================================
    # Validate Parameters
    # =========================================================================
    if population < 10:
        return JsonResponse({"error": "Population must be at least 10"}, status=400)
    
    if initial_infected >= population:
        initial_infected = max(1, population // 10)
    
    # Clamp probabilities to valid range
    infection_prob = max(0.0, min(1.0, infection_prob))
    recovery_prob = max(0.0, min(1.0, recovery_prob))
    vaccination_rate = max(0.0, min(0.9, vaccination_rate))  # Max 90% vaccinated
    
    # =========================================================================
    # Create and Run Simulation
    # =========================================================================
    try:
        sim = SEIRSimulation(
            n=population,
            network_type=network_type,
            initial_infected=initial_infected,
            infection_prob=infection_prob,
            recovery_prob=recovery_prob,
            incubation_prob=incubation_prob,
            mortality_rate=mortality_rate,
            vaccination_rate=vaccination_rate,
            vaccine_effectiveness=vaccine_effectiveness,
            quarantine_enabled=quarantine_enabled,
            quarantine_effectiveness=quarantine_effectiveness,
            **network_kwargs
        )
        
        graph, history, statistics = sim.run(max_steps=max_steps)
        
        return JsonResponse({
            "graph": graph,
            "history": history,
            "statistics": statistics
        })
        
    except Exception as e:
        return JsonResponse({
            "error": f"Simulation error: {str(e)}"
        }, status=500)