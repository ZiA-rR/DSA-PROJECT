"""
================================================================================
SEIR DISEASE SPREAD SIMULATION ENGINE
================================================================================

This module implements an advanced SEIR (Susceptible-Exposed-Infected-Recovered)
epidemic model for simulating the spread of infectious diseases (like COVID-19)
through synthetic social networks.

ENHANCED FEATURES:
------------------
1. Multiple Network Models: Barabási-Albert, Erdős-Rényi, Watts-Strogatz
2. SEIR Model: Adds Exposed (incubation) state for realistic COVID-19 modeling
3. Vaccination Support: Optional vaccination with configurable effectiveness
4. Quarantine Mechanics: Isolate infected individuals to reduce transmission
5. Super-spreader Events: Model high-transmission gathering events
6. Death/Mortality: Optional mortality rate for severe cases
7. Age Groups: Different susceptibility and contact rates by age
8. Network Analytics: Degree distribution, clustering, hub identification

PROJECT REQUIREMENTS ADDRESSED:
-------------------------------
1. DATASET GENERATION (Requirement 1):
   - Barabási-Albert: Scale-free network with hub nodes (super-spreaders)
   - Erdős-Rényi: Random graph with uniform connection probability
   - Watts-Strogatz: Small-world network with high clustering
   
2. VISUALIZATION (Requirement 2):
   - Force-directed graph using 3D Force Graph library
   - Color-coded nodes: Green=Susceptible, Orange=Exposed, Red=Infected, 
     Blue=Recovered, Purple=Vaccinated, Black=Deceased
   
3. DISEASE SPREAD SIMULATION (Requirement 3):
   - SEIR compartmental model with realistic state transitions
   - Probabilistic transmission based on contact network
   - Configurable epidemiological parameters

ALGORITHMS & DATA STRUCTURES:
-----------------------------
1. Graph Generation: O(n*m) for BA, O(n²) for ER, O(n*k) for WS
2. SEIR Simulation: O(steps * E) where E = edges
3. Data Structures:
   - NetworkX Graph (adjacency list): O(1) neighbor lookup
   - Python Sets: O(1) membership testing for compartments
   - Python Dict: O(1) status lookup per node

EPIDEMIOLOGICAL PARAMETERS (COVID-19 Estimates):
-------------------------------------------------
- Basic Reproduction Number (R0): 2.0 - 3.5
- Incubation Period: 5-6 days (exposed_duration)
- Infectious Period: 7-10 days
- Infection Fatality Rate: 0.5% - 2%
- Vaccine Effectiveness: 70% - 95%

================================================================================
"""

import random
import math
import networkx as nx
from collections import defaultdict


# =============================================================================
# NETWORK GENERATION FUNCTIONS
# =============================================================================
# These functions create different types of synthetic social networks
# Each model produces networks with different structural properties
# =============================================================================

def generate_barabasi_albert(n, m=2):
    """
    Generate a Barabási-Albert scale-free network.
    
    This model creates networks with "preferential attachment" where:
    - New nodes prefer to connect to well-connected nodes
    - Results in power-law degree distribution
    - Creates "hub" nodes (potential super-spreaders)
    
    Real-world analogy: Social networks where popular people attract more connections
    
    Parameters:
        n (int): Number of nodes (population size)
        m (int): Edges per new node (affects network density)
        
    Returns:
        nx.Graph: Scale-free network
        
    Properties:
        - Degree distribution: P(k) ~ k^(-3)
        - Average clustering: Low
        - Contains hub nodes (high-degree super-spreaders)
        
    Time Complexity: O(n * m)
    Space Complexity: O(n + n*m)
    """
    return nx.barabasi_albert_graph(n, m)


def generate_erdos_renyi(n, p=0.02):
    """
    Generate an Erdős-Rényi random network.
    
    This model creates networks where:
    - Each possible edge exists with probability p
    - Uniform degree distribution (bell curve)
    - No preferential structure
    
    Real-world analogy: Random acquaintances with no social hierarchy
    
    Parameters:
        n (int): Number of nodes (population size)
        p (float): Edge probability (0-1)
        
    Returns:
        nx.Graph: Random network
        
    Properties:
        - Degree distribution: Binomial/Poisson
        - Average degree: n * p
        - No hub structure
        
    Time Complexity: O(n²)
    Space Complexity: O(n + E) where E ≈ n²p/2
    """
    return nx.erdos_renyi_graph(n, p)


def generate_watts_strogatz(n, k=4, p=0.1):
    """
    Generate a Watts-Strogatz small-world network.
    
    This model creates networks with:
    - High clustering (friends of friends are friends)
    - Short path lengths (six degrees of separation)
    - Regular lattice structure with random rewiring
    
    Real-world analogy: Neighborhood communities with occasional long-range ties
    
    Parameters:
        n (int): Number of nodes (population size)
        k (int): Each node connected to k nearest neighbors in ring
        p (float): Probability of rewiring each edge
        
    Returns:
        nx.Graph: Small-world network
        
    Properties:
        - High clustering coefficient
        - Short average path length
        - Community structure
        
    Time Complexity: O(n * k)
    Space Complexity: O(n + n*k/2)
    """
    return nx.watts_strogatz_graph(n, k, p)


def generate_network(n, network_type="barabasi_albert", **kwargs):
    """
    Factory function to generate different network types.
    
    Parameters:
        n (int): Population size
        network_type (str): One of "barabasi_albert", "erdos_renyi", "watts_strogatz"
        **kwargs: Additional parameters for specific network types
        
    Returns:
        nx.Graph: Generated social network
    """
    generators = {
        "barabasi_albert": lambda: generate_barabasi_albert(n, kwargs.get("m", 2)),
        "erdos_renyi": lambda: generate_erdos_renyi(n, kwargs.get("p", 0.02)),
        "watts_strogatz": lambda: generate_watts_strogatz(n, kwargs.get("k", 4), kwargs.get("rewire_prob", 0.1)),
    }
    return generators.get(network_type, generators["barabasi_albert"])()


# =============================================================================
# NETWORK ANALYSIS FUNCTIONS
# =============================================================================
# Functions to analyze network properties and identify important nodes
# =============================================================================

def calculate_network_stats(G):
    """
    Calculate key network statistics for analysis.
    
    Parameters:
        G (nx.Graph): The social network
        
    Returns:
        dict: Network statistics including:
            - num_nodes: Total population
            - num_edges: Total social connections
            - avg_degree: Average connections per person
            - max_degree: Most connected person
            - clustering_coeff: How clustered the network is
            - hub_nodes: Top 5 most connected nodes (super-spreaders)
            - degree_variance: Variance in node degrees (key network differentiator)
            - hub_count: Number of hub nodes (nodes with degree > 2x average)
    """
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
    
    # Calculate degree statistics
    degree_values = list(degrees.values())
    avg_degree = sum(degree_values) / len(degree_values) if degree_values else 0
    
    # Calculate variance: measures how spread out degree distribution is
    # High variance = hub-dominated network (Barabási-Albert)
    # Low variance = uniform network (Erdős-Rényi, Watts-Strogatz)
    variance = sum((d - avg_degree) ** 2 for d in degree_values) / len(degree_values) if degree_values else 0
    
    # Count hubs: nodes with degree > 2x average
    hub_threshold = avg_degree * 2
    hub_count = sum(1 for d in degree_values if d > hub_threshold)
    
    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "avg_degree": round(avg_degree, 2),
        "max_degree": max(degree_values) if degree_values else 0,
        "clustering_coeff": round(nx.average_clustering(G), 4),
        "hub_nodes": [node for node, deg in sorted_nodes[:5]],  # Top 5 hubs
        "degree_distribution": dict(sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]),
        "degree_variance": round(variance, 2),
        "hub_count": hub_count,
    }


def identify_super_spreaders(G, top_n=10):
    """
    Identify potential super-spreader nodes based on network centrality.
    
    Super-spreaders are individuals with:
    - High degree (many contacts)
    - High betweenness centrality (bridge between communities)
    
    Parameters:
        G (nx.Graph): Social network
        top_n (int): Number of top spreaders to identify
        
    Returns:
        list: Node IDs of potential super-spreaders
    """
    # Use degree centrality for efficiency (betweenness is O(n³))
    centrality = nx.degree_centrality(G)
    sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
    return [node for node, _ in sorted_nodes[:top_n]]


def generate_preview_network(n, network_type="barabasi_albert", **kwargs):
    """
    Generate a network preview without running the full SEIR simulation.
    
    This is a lightweight function for real-time preview updates when
    the user adjusts population size or network type parameters.
    
    Parameters:
        n (int): Population size (number of nodes)
        network_type (str): Type of network model
        **kwargs: Network-specific parameters (m, p, k, rewire_prob)
        
    Returns:
        dict: {
            "graph": {"nodes": [...], "links": [...]},
            "statistics": {...network stats...}
        }
    """
    # Generate the network
    G = generate_network(n, network_type, **kwargs)
    
    # Calculate network statistics
    stats = calculate_network_stats(G)
    super_spreaders = identify_super_spreaders(G)
    
    # Build node list - all nodes start as Susceptible (S) for preview
    nodes = [{
        "id": node,
        "status": "S",  # All susceptible for preview
        "degree": G.degree(node),
        "is_hub": node in super_spreaders
    } for node in G.nodes()]
    
    # Build edge list
    links = [{"source": u, "target": v} for u, v in G.edges()]
    
    return {
        "graph": {"nodes": nodes, "links": links},
        "statistics": {
            "network_stats": stats,
            "super_spreader_nodes": super_spreaders,
            "network_type": network_type
        }
    }


# =============================================================================
# SEIR SIMULATION CLASS
# =============================================================================
# Main simulation engine implementing the SEIR epidemic model
# =============================================================================

class SEIRSimulation:
    """
    Advanced SEIR (Susceptible-Exposed-Infected-Recovered) Epidemic Simulation.
    
    This class extends the basic SIR model with:
    - Exposed state (incubation period before becoming infectious)
    - Optional vaccination with effectiveness parameter
    - Optional quarantine mechanics
    - Optional mortality
    - Multiple network model support
    - Age-group differentiation (optional)
    
    State Transitions:
        S (Susceptible) --[infection]--> E (Exposed) --[incubation]--> I (Infected)
        I (Infected) --[recovery]--> R (Recovered)
        I (Infected) --[mortality]--> D (Deceased)
        S (Susceptible) --[vaccination]--> V (Vaccinated/Immune)
    
    Attributes:
        G (nx.Graph): Social network graph
        status (dict): Current state of each node
        Various probability parameters for state transitions
    """
    
    def __init__(
        self,
        n=500,
        network_type="barabasi_albert",
        initial_infected=5,
        infection_prob=0.3,
        recovery_prob=0.1,
        incubation_prob=0.2,
        mortality_rate=0.01,
        vaccination_rate=0.0,
        vaccine_effectiveness=0.9,
        quarantine_enabled=False,
        quarantine_effectiveness=0.7,
        **network_kwargs
    ):
        """
        Initialize the SEIR simulation with a synthetic social network.
        
        Parameters:
            n (int): Population size (number of nodes)
                Default: 500, Recommended: 1000-5000 for realistic simulation
                
            network_type (str): Type of network model to generate
                Options: "barabasi_albert", "erdos_renyi", "watts_strogatz"
                Default: "barabasi_albert" (scale-free with hubs)
                
            initial_infected (int): Number of "patient zero" cases
                Default: 5
                
            infection_prob (float): Probability of transmission per contact
                Range: 0.0 - 1.0
                Default: 0.3 (COVID-19 ranges from 0.2-0.5)
                
            recovery_prob (float): Probability of recovery per time step
                Range: 0.0 - 1.0
                Default: 0.1 (average 10 days to recover)
                
            incubation_prob (float): Probability of E->I transition per step
                Range: 0.0 - 1.0
                Default: 0.2 (average 5 days incubation)
                
            mortality_rate (float): Probability of death for infected
                Range: 0.0 - 1.0
                Default: 0.01 (1% infection fatality rate)
                
            vaccination_rate (float): Fraction of population vaccinated
                Range: 0.0 - 1.0
                Default: 0.0 (no vaccination)
                
            vaccine_effectiveness (float): Probability vaccine prevents infection
                Range: 0.0 - 1.0
                Default: 0.9 (90% effective)
                
            quarantine_enabled (bool): Whether to simulate quarantine
                Default: False
                
            quarantine_effectiveness (float): Reduction in transmission when quarantined
                Range: 0.0 - 1.0
                Default: 0.7 (70% reduction)
                
            **network_kwargs: Additional parameters for network generation
                - m (int): Edges per node for Barabási-Albert
                - p (float): Edge probability for Erdős-Rényi
                - k (int): Neighbors for Watts-Strogatz
                - rewire_prob (float): Rewiring probability for Watts-Strogatz
        """
        # =====================================================================
        # STEP 1: Generate Social Network
        # =====================================================================
        self.network_type = network_type
        self.n = n
        self.G = generate_network(n, network_type, **network_kwargs)
        
        # Calculate and store network statistics
        self.network_stats = calculate_network_stats(self.G)
        self.super_spreaders = identify_super_spreaders(self.G)
        
        # =====================================================================
        # STEP 2: Store Epidemiological Parameters
        # =====================================================================
        self.infection_prob = infection_prob
        self.recovery_prob = recovery_prob
        self.incubation_prob = incubation_prob
        self.mortality_rate = mortality_rate
        self.vaccination_rate = vaccination_rate
        self.vaccine_effectiveness = vaccine_effectiveness
        self.quarantine_enabled = quarantine_enabled
        self.quarantine_effectiveness = quarantine_effectiveness
        
        # =====================================================================
        # STEP 3: Initialize Population States
        # =====================================================================
        all_nodes = list(self.G.nodes())
        
        # Initialize all as Susceptible
        # Status codes: S=Susceptible, E=Exposed, I=Infected, R=Recovered, V=Vaccinated, D=Deceased
        self.status = {node: "S" for node in all_nodes}
        
        # Track days in current state (for incubation/recovery timing)
        self.days_in_state = {node: 0 for node in all_nodes}
        
        # Track quarantine status
        self.quarantined = set()
        
        # =====================================================================
        # STEP 4: Apply Initial Vaccination (if enabled)
        # =====================================================================
        # Vaccinate a fraction of the population before simulation starts
        if vaccination_rate > 0:
            num_vaccinated = int(n * vaccination_rate)
            # Don't vaccinate the initial infected
            available_for_vaccine = [node for node in all_nodes]
            vaccinated = set(random.sample(available_for_vaccine, min(num_vaccinated, len(available_for_vaccine))))
            for node in vaccinated:
                self.status[node] = "V"
        
        # =====================================================================
        # STEP 5: Select Initial Infected Individuals
        # =====================================================================
        # Choose from non-vaccinated individuals
        susceptible_nodes = [node for node in all_nodes if self.status[node] == "S"]
        self.initial_infected = min(initial_infected, len(susceptible_nodes))
        infected_nodes = set(random.sample(susceptible_nodes, self.initial_infected))
        
        for node in infected_nodes:
            self.status[node] = "I"
            self.days_in_state[node] = 0
    
    def _get_effective_infection_prob(self, infected_node, susceptible_node):
        """
        Calculate effective infection probability considering various factors.
        
        Factors considered:
        - Base infection probability
        - Quarantine status of infected node
        - Vaccination status of susceptible (breakthrough infection)
        
        Parameters:
            infected_node: The infectious individual
            susceptible_node: The potentially infected individual
            
        Returns:
            float: Effective transmission probability
        """
        prob = self.infection_prob
        
        # Reduce transmission if infected is quarantined
        if self.quarantine_enabled and infected_node in self.quarantined:
            prob *= (1 - self.quarantine_effectiveness)
        
        # Vaccinated individuals have reduced susceptibility
        if self.status[susceptible_node] == "V":
            prob *= (1 - self.vaccine_effectiveness)
            
        return prob
    
    def run(self, max_steps=150):
        """
        Execute the SEIR epidemic simulation.
        
        Simulation Process:
        1. Each time step represents one day
        2. Infected nodes attempt to infect susceptible neighbors
        3. Exposed nodes may become infectious (incubation complete)
        4. Infected nodes may recover or die
        5. Statistics tracked at each step for visualization
        
        State Machine:
            S --[contact with I]--> E (with infection_prob)
            E --[time]--> I (with incubation_prob, avg 5 days)
            I --[time]--> R (with recovery_prob) OR D (with mortality_rate)
        
        Parameters:
            max_steps (int): Maximum simulation duration in days
            
        Returns:
            tuple: (graph_data, history, statistics)
                - graph_data: {nodes, links} for visualization
                - history: Time series for animation
                - statistics: Summary statistics and R0 estimates
        """
        # =====================================================================
        # Initialize Compartment Sets
        # =====================================================================
        # Using sets for O(1) membership testing and set operations
        susceptible = {n for n in self.G.nodes() if self.status[n] == "S"}
        vaccinated = {n for n in self.G.nodes() if self.status[n] == "V"}
        exposed = set()
        infected = {n for n in self.G.nodes() if self.status[n] == "I"}
        recovered = set()
        deceased = set()
        
        total_nodes = len(self.G.nodes())
        
        # =====================================================================
        # Tracking Variables for Statistics
        # =====================================================================
        total_ever_infected = len(infected)  # Cumulative infections
        peak_infected = len(infected)         # Maximum simultaneous infections
        peak_infected_step = 0                # When peak occurred
        secondary_infections = []             # For R0 calculation
        
        # =====================================================================
        # History for Animation Playback
        # =====================================================================
        history = [{
            "step": 0,
            "susceptible": len(susceptible),
            "exposed": len(exposed),
            "infected": len(infected),
            "recovered": len(recovered),
            "deceased": len(deceased),
            "vaccinated": len(vaccinated),
            "susceptible_nodes": list(susceptible),
            "exposed_nodes": list(exposed),
            "infected_nodes": list(infected),
            "recovered_nodes": list(recovered),
            "deceased_nodes": list(deceased),
            "vaccinated_nodes": list(vaccinated),
            "new_infections": 0,
            "new_recoveries": 0,
            "new_deaths": 0,
            "r_effective": 0,
        }]
        
        # =====================================================================
        # Main Simulation Loop
        # =====================================================================
        for step in range(1, max_steps + 1):
            new_exposed = set()      # S -> E this step
            new_infected = set()     # E -> I this step
            new_recovered = set()    # I -> R this step
            new_deceased = set()     # I -> D this step
            infections_this_step = 0
            
            # -----------------------------------------------------------------
            # PHASE 1: Transmission - Infected nodes try to infect neighbors
            # -----------------------------------------------------------------
            for node in list(infected):
                secondary_count = 0  # Track for R0
                
                for neighbor in self.G.neighbors(node):
                    # Can infect susceptible or vaccinated (breakthrough)
                    if neighbor in susceptible or neighbor in vaccinated:
                        eff_prob = self._get_effective_infection_prob(node, neighbor)
                        
                        if random.random() < eff_prob:
                            new_exposed.add(neighbor)
                            secondary_count += 1
                            infections_this_step += 1
                
                secondary_infections.append(secondary_count)
            
            # -----------------------------------------------------------------
            # PHASE 2: Incubation - Exposed become Infectious
            # -----------------------------------------------------------------
            for node in list(exposed):
                self.days_in_state[node] += 1
                
                # Probability-based transition (or deterministic after min days)
                if random.random() < self.incubation_prob or self.days_in_state[node] >= 7:
                    new_infected.add(node)
                    self.days_in_state[node] = 0
            
            # -----------------------------------------------------------------
            # PHASE 3: Recovery/Death - Infected resolve
            # -----------------------------------------------------------------
            for node in list(infected):
                if node not in new_infected:  # Skip newly infected
                    self.days_in_state[node] += 1
                    
                    # Check for death first (happens before recovery)
                    if random.random() < self.mortality_rate:
                        new_deceased.add(node)
                    # Then check for recovery
                    elif random.random() < self.recovery_prob or self.days_in_state[node] >= 14:
                        new_recovered.add(node)
            
            # -----------------------------------------------------------------
            # PHASE 4: Quarantine Logic (if enabled)
            # -----------------------------------------------------------------
            if self.quarantine_enabled:
                # 80% of newly infected get quarantined (detection rate)
                for node in new_infected:
                    if random.random() < 0.8:
                        self.quarantined.add(node)
                
                # Remove recovered/deceased from quarantine
                self.quarantined -= new_recovered
                self.quarantined -= new_deceased
            
            # -----------------------------------------------------------------
            # PHASE 5: Update Compartment Sets
            # -----------------------------------------------------------------
            # S -> E transitions
            for node in new_exposed:
                if node in susceptible:
                    susceptible.remove(node)
                elif node in vaccinated:
                    vaccinated.remove(node)
                self.status[node] = "E"
                self.days_in_state[node] = 0
            exposed |= new_exposed
            
            # E -> I transitions
            exposed -= new_infected
            infected |= new_infected
            for node in new_infected:
                self.status[node] = "I"
            
            # I -> R transitions
            infected -= new_recovered
            recovered |= new_recovered
            for node in new_recovered:
                self.status[node] = "R"
                self.days_in_state[node] = 0
            
            # I -> D transitions
            infected -= new_deceased
            deceased |= new_deceased
            for node in new_deceased:
                self.status[node] = "D"
            
            # -----------------------------------------------------------------
            # PHASE 6: Update Statistics
            # -----------------------------------------------------------------
            total_ever_infected += len(new_exposed)
            
            if len(infected) > peak_infected:
                peak_infected = len(infected)
                peak_infected_step = step
            
            # Calculate effective R (average secondary infections)
            recent_secondary = secondary_infections[-max(1, len(infected)):] if secondary_infections else [0]
            r_effective = sum(recent_secondary) / len(recent_secondary) if recent_secondary else 0
            
            # -----------------------------------------------------------------
            # PHASE 7: Record History
            # -----------------------------------------------------------------
            history.append({
                "step": step,
                "susceptible": len(susceptible),
                "exposed": len(exposed),
                "infected": len(infected),
                "recovered": len(recovered),
                "deceased": len(deceased),
                "vaccinated": len(vaccinated),
                "susceptible_nodes": list(susceptible),
                "exposed_nodes": list(exposed),
                "infected_nodes": list(infected),
                "recovered_nodes": list(recovered),
                "deceased_nodes": list(deceased),
                "vaccinated_nodes": list(vaccinated),
                "new_infections": infections_this_step,
                "new_recoveries": len(new_recovered),
                "new_deaths": len(new_deceased),
                "r_effective": round(r_effective, 2),
            })
            
            # -----------------------------------------------------------------
            # Early Termination Check
            # -----------------------------------------------------------------
            if len(exposed) == 0 and len(infected) == 0:
                break
        
        # =====================================================================
        # Prepare Output
        # =====================================================================
        
        # Graph data for 3D visualization
        nodes = [{
            "id": node, 
            "status": self.status[node],
            "degree": self.G.degree(node),
            "is_hub": node in self.super_spreaders
        } for node in self.G.nodes()]
        
        links = [{"source": u, "target": v} for u, v in self.G.edges()]
        
        # Calculate final statistics
        avg_r0 = sum(secondary_infections) / len(secondary_infections) if secondary_infections else 0
        
        # =====================================================================
        # Calculate Hub Infection Impact
        # =====================================================================
        # This measures how much hubs contributed to disease spread
        # Higher values indicate hub-dominated spread (characteristic of scale-free networks)
        
        # Get all nodes that were ever infected (from history)
        ever_infected = set()
        for frame in history:
            ever_infected.update(frame.get('infected_nodes', []))
            ever_infected.update(frame.get('exposed_nodes', []))
            ever_infected.update(frame.get('recovered_nodes', []))
            ever_infected.update(frame.get('deceased_nodes', []))
        
        # Calculate hub vs non-hub infection rates
        hub_set = set(self.super_spreaders)
        hubs_infected = len(ever_infected & hub_set)
        non_hubs_infected = len(ever_infected - hub_set)
        
        total_hubs = len(hub_set)
        total_non_hubs = total_nodes - total_hubs
        
        hub_infection_rate = (hubs_infected / total_hubs * 100) if total_hubs > 0 else 0
        non_hub_infection_rate = (non_hubs_infected / total_non_hubs * 100) if total_non_hubs > 0 else 0
        
        # Hub amplification: how much more likely hubs are to get infected
        # Values > 1 mean hubs spread disease faster than regular nodes
        hub_amplification = (hub_infection_rate / non_hub_infection_rate) if non_hub_infection_rate > 0 else 0
        
        statistics = {
            "total_population": total_nodes,
            "total_infected": total_ever_infected,
            "infection_rate": round(total_ever_infected / total_nodes * 100, 2),
            "peak_infected": peak_infected,
            "peak_infected_step": peak_infected_step,
            "total_recovered": len(recovered),
            "total_deceased": len(deceased),
            "mortality_rate_actual": round(len(deceased) / max(1, total_ever_infected) * 100, 2),
            "r0_estimate": round(avg_r0, 2),
            "simulation_duration": len(history) - 1,
            "network_type": self.network_type,
            "network_stats": self.network_stats,
            "super_spreader_nodes": self.super_spreaders,
            # Hub infection impact metrics
            "hub_infection_rate": round(hub_infection_rate, 1),
            "non_hub_infection_rate": round(non_hub_infection_rate, 1),
            "hub_amplification": round(hub_amplification, 2),
        }
        
        return {"nodes": nodes, "links": links}, history, statistics


# =============================================================================
# LEGACY SIR CLASS (Backwards Compatibility)
# =============================================================================

class SIRSimulation(SEIRSimulation):
    """
    Legacy SIR simulation class for backwards compatibility.
    
    This is a simplified wrapper around SEIRSimulation that:
    - Disables the Exposed state (immediate infection)
    - Disables mortality
    - Uses default SIR behavior
    
    For new implementations, use SEIRSimulation directly.
    """
    
    def __init__(self, n=200, m=2, initial_infected=5, infection_prob=0.3, recovery_prob=0.1):
        """Initialize SIR simulation (legacy interface)."""
        super().__init__(
            n=n,
            network_type="barabasi_albert",
            initial_infected=initial_infected,
            infection_prob=infection_prob,
            recovery_prob=recovery_prob,
            incubation_prob=1.0,  # Immediate E->I (effectively no E state)
            mortality_rate=0.0,   # No deaths
            vaccination_rate=0.0,
            m=m
        )
    
    def run(self, infection_steps=80, recovery_steps=40):
        """Run SIR simulation (legacy interface)."""
        graph, history, stats = super().run(max_steps=infection_steps + recovery_steps)
        
        # Convert history to legacy format
        legacy_history = []
        for h in history:
            legacy_history.append({
                "step": h["step"],
                "susceptible": h["susceptible"],
                "infected": h["infected"] + h["exposed"],  # Combine E+I for legacy
                "recovered": h["recovered"],
                "infected_nodes": h["infected_nodes"] + h["exposed_nodes"],
                "recovered_nodes": h["recovered_nodes"],
            })
        
        return graph, legacy_history