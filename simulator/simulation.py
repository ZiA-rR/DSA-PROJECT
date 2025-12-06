import random
import networkx as nx


class SIRSimulation:
    def __init__(self, n=200, m=2, initial_infected=5, infection_prob=0.3, recovery_prob=0.1):
        self.G = nx.barabasi_albert_graph(n, m)
        self.infection_prob = infection_prob
        self.recovery_prob = recovery_prob

        all_nodes = list(self.G.nodes())
        self.status = {node: "S" for node in all_nodes}
        self.infected = set(random.sample(all_nodes, min(initial_infected, len(all_nodes))))
        for node in self.infected:
            self.status[node] = "I"

    def run(self, infection_steps=80, recovery_steps=40):
        total_nodes = len(self.G.nodes())
        infected = set(self.infected)
        susceptible = set(self.G.nodes()) - infected
        recovered = set()

        history = [{
            "step": 0,
            "susceptible": total_nodes,
            "infected": 0,
            "recovered": 0,
            "infected_nodes": [],
            "recovered_nodes": [],
        }]

        step = 1
        # Infection phase
        while susceptible and step <= infection_steps:
            new_infected = set()
            for node in infected:
                for neighbor in self.G.neighbors(node):
                    if neighbor in susceptible and random.random() < self.infection_prob:
                        new_infected.add(neighbor)

            if not new_infected and susceptible:
                carrier = random.choice(tuple(infected))
                neighbor_pool = [n for n in self.G.neighbors(carrier) if n in susceptible]
                if neighbor_pool:
                    new_infected.add(random.choice(neighbor_pool))
                else:
                    new_infected.add(random.choice(tuple(susceptible)))

            for node in new_infected:
                self.status[node] = "I"

            susceptible -= new_infected
            infected |= new_infected

            history.append({
                "step": step,
                "susceptible": len(susceptible),
                "infected": len(infected),
                "recovered": len(recovered),
                "infected_nodes": list(infected),
                "recovered_nodes": list(recovered),
            })
            step += 1

        # Recovery phase
        max_total_steps = infection_steps + recovery_steps
        while infected and step <= max_total_steps:
            new_recovered = {node for node in infected if random.random() < self.recovery_prob}
            if not new_recovered:
                new_recovered = {random.choice(tuple(infected))}

            for node in new_recovered:
                self.status[node] = "R"

            infected -= new_recovered
            recovered |= new_recovered

            history.append({
                "step": step,
                "susceptible": len(susceptible),
                "infected": len(infected),
                "recovered": len(recovered),
                "infected_nodes": list(infected),
                "recovered_nodes": list(recovered),
            })
            step += 1

        nodes = [{"id": node, "status": self.status[node]} for node in self.G.nodes()]
        links = [{"source": u, "target": v} for u, v in self.G.edges()]
        return {"nodes": nodes, "links": links}, history