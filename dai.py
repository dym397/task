"""
Enhanced NSGA-II for Collaborative UAV-Rider Delivery Routing Problem (CUDRP)
Author: Research Team
Version: 1.4 (case study: 3D scatter + color-coded 4th objective + parallel coordinates; ENSGA-II only)
Python 3.9 Required
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from typing import List, Tuple, Dict, Any, Optional
import time
import random
from dataclasses import dataclass
from enum import Enum
import warnings
# ==================== Academic Plotting Style Patch ====================
import matplotlib.pyplot as plt

def set_academic_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],  # Translated English comment
        "mathtext.fontset": "stix",  # Translated English comment
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.dpi": 300,  # Translated English comment
        "savefig.dpi": 300,
        "lines.linewidth": 1.5,
        "axes.grid": True,  # Translated English comment
        "grid.alpha": 0.3,  # Translated English comment
        "grid.linestyle": "--",
    })

# Apply the style immediately
set_academic_style()
# =======================================================================
warnings.filterwarnings("ignore")

# ==================== Data Structures ====================

@dataclass
class Node:
    """Represents a location in the delivery network"""
    node_id: int
    node_type: str  # 'depot', 'restaurant', 'customer', 'rendezvous'
    x: float
    y: float
    demand: float = 0
    service_time: float = 0
    time_window: Tuple[float, float] = (0, 0)
    preparation_time: float = 0


@dataclass
class Instance:
    """Problem instance data container"""
    nodes: Dict[int, Node]
    uav_speed: float = 40.0  # km/h
    rider_speed: float = 15.0  # km/h
    uav_capacity: float = 5.0  # kg
    rider_capacity: float = 20.0  # kg
    uav_endurance: float = 45.0  # minutes
    max_waiting_time: float = 10.0  # minutes
    uav_cost_per_km: float = 0.15
    rider_cost_per_km: float = 0.25
    uav_fixed_cost: float = 50.0
    rider_fixed_cost: float = 30.0
    uav_emission_factor: float = 0.05  # kg CO2/km
    rider_emission_factor: float = 0.10  # kg CO2/km


class Algorithm(Enum):
    """Enumeration of algorithms for comparison"""
    E_NSGA_II = "E-NSGA-II"
    NSGA_II = "NSGA-II"
    MOPSO = "MOPSO"
    EPSILON_MOEA = "EPSILON-MOEA"


# ==================== Instance Generator ====================

class InstanceGenerator:
    """Generates test instances for CUDRP"""

    @staticmethod
    def generate_instance(scale: str, instance_id: int) -> Instance:
        """Generate instance based on scale"""
        if scale == "small":
            n_customers = random.randint(10, 20)
            n_restaurants = random.randint(3, 5)
            n_rendezvous = random.randint(2, 3)
            radius = random.uniform(0.5, 2.0)
            time_window_width = random.uniform(30, 60)
        elif scale == "medium":  # Translated English comment
            n_customers = random.randint(25, 40)
            n_restaurants = random.randint(6, 8)
            n_rendezvous = random.randint(3, 5)
            radius = random.uniform(1.5, 3.0)
            time_window_width = random.uniform(40, 75)
        elif scale == "large":
            n_customers = random.randint(50, 100)
            n_restaurants = random.randint(8, 12)
            n_rendezvous = random.randint(5, 8)
            radius = random.uniform(2.0, 5.0)
            time_window_width = random.uniform(45, 90)

        nodes: Dict[int, Node] = {}
        node_id = 0

        # Depot
        nodes[node_id] = Node(node_id, "depot", 0, 0)
        node_id += 1

        # Restaurants (clustered)
        restaurant_clusters = random.randint(2, 4)
        for cluster in range(restaurant_clusters):
            cluster_x = random.uniform(-radius * 0.5, radius * 0.5)
            cluster_y = random.uniform(-radius * 0.5, radius * 0.5)
            cluster_size = n_restaurants // restaurant_clusters + (
                1 if cluster < n_restaurants % restaurant_clusters else 0
            )

            for _ in range(cluster_size):
                x = cluster_x + random.uniform(-radius * 0.2, radius * 0.2)
                y = cluster_y + random.uniform(-radius * 0.2, radius * 0.2)
                nodes[node_id] = Node(
                    node_id,
                    "restaurant",
                    x,
                    y,
                    demand=0,
                    preparation_time=random.uniform(10, 30),
                )
                node_id += 1

        # Customers (dispersed)
        for _ in range(n_customers):
            angle = random.uniform(0, 2 * np.pi)
            distance = random.uniform(0.2 * radius, radius)
            x = float(distance * np.cos(angle))
            y = float(distance * np.sin(angle))

            start_time = random.uniform(0, 240 - time_window_width)
            end_time = start_time + time_window_width

            nodes[node_id] = Node(
                node_id,
                "customer",
                x,
                y,
                demand=random.uniform(1, 5),
                service_time=3,
                time_window=(start_time, end_time),
            )
            node_id += 1

        # Rendezvous points
        for i in range(n_rendezvous):
            if i == 0:
                x = random.uniform(-radius * 0.1, radius * 0.1)
                y = random.uniform(-radius * 0.1, radius * 0.1)
            elif i == 1:
                customer_coords = [(n.x, n.y) for n in nodes.values() if n.node_type == "customer"]
                if customer_coords:
                    avg_x = float(np.mean([c[0] for c in customer_coords]))
                    avg_y = float(np.mean([c[1] for c in customer_coords]))
                    x = avg_x + random.uniform(-radius * 0.1, radius * 0.1)
                    y = avg_y + random.uniform(-radius * 0.1, radius * 0.1)
                else:
                    x = random.uniform(-radius * 0.3, radius * 0.3)
                    y = random.uniform(-radius * 0.3, radius * 0.3)
            else:
                x = random.uniform(-radius * 0.7, radius * 0.7)
                y = random.uniform(-radius * 0.7, radius * 0.7)

            nodes[node_id] = Node(node_id, "rendezvous", x, y)
            node_id += 1

        return Instance(nodes)


# ==================== Solution Representation ====================

class Chromosome:
    """Solution representation for CUDRP"""

    def __init__(self, instance: Instance):
        self.instance = instance
        self.uav_sequence: List[int] = []
        self.rider_assignment: Dict[int, int] = {}
        self.rider_routes: List[Tuple[int, List[int]]] = []
        self.transfer_mapping: Dict[int, int] = {}
        self.objectives = [float("inf")] * 4
        self.constraint_violation: float = 0.0
        self.rank: int = 0
        self.crowding_distance: float = 0.0

    # ====== Class: Chromosome ======
    def initialize_random(self):
        """Random initialization (paper-consistent):
        - Multiple UAV routes separated by depot marker 0.
        - Each restaurant appears exactly once in the whole chromosome.
        - After each restaurant, visit its assigned rendezvous (transfer point).
        """
        nodes = self.instance.nodes

        restaurants = [n.node_id for n in nodes.values() if n.node_type == "restaurant"]
        rendezvous = [n.node_id for n in nodes.values() if n.node_type == "rendezvous"]
        customers = [n.node_id for n in nodes.values() if n.node_type == "customer"]

        # -------- 1) transfer mapping (restaurant -> rendezvous) --------
        self.transfer_mapping = {}
        if restaurants:
            if rendezvous:
                for r in restaurants:
                    self.transfer_mapping[r] = random.choice(rendezvous)
            else:
                # fallback: no rendezvous -> map to depot
                for r in restaurants:
                    self.transfer_mapping[r] = 0

        # -------- 2) build multi-UAV routes (0-separated) --------
        if not restaurants:
            self.uav_sequence = [0, 0]
        else:
            # heuristic: more restaurants -> more UAV routes (cap)
            max_uavs = min(10, max(1, len(restaurants) // 6 + 1))
            n_uavs = random.randint(1, max_uavs)

            rest_shuffled = restaurants.copy()
            random.shuffle(rest_shuffled)

            # round-robin partition into n_uavs routes
            restaurant_routes = [[] for _ in range(n_uavs)]
            for idx, r in enumerate(rest_shuffled):
                restaurant_routes[idx % n_uavs].append(r)

            # build sequence: 0 | r, t, r, t ... | 0 | ...
            seq = [0]
            for route in restaurant_routes:
                if not route:
                    continue
                for r in route:
                    seq.append(r)
                    seq.append(self.transfer_mapping.get(r, 0))
                seq.append(0)

            if seq[-1] != 0:
                seq.append(0)
            self.uav_sequence = seq

        # -------- 3) rider assignment (rendezvous -> rider id) --------
        self.rider_assignment = {}
        n_riders = min(len(customers) // 10 + 1, 10) if customers else 1
        if rendezvous:
            for t in rendezvous:
                self.rider_assignment[t] = random.randint(0, n_riders - 1)

        # -------- 4) rider routes (split by capacity and length cap) --------
        self.rider_routes = []
        if customers:
            cust_shuffled = customers.copy()
            random.shuffle(cust_shuffled)

            route = []
            current_load = 0.0
            rider_id = 0

            for c in cust_shuffled:
                customer = nodes[c]
                if (current_load + customer.demand > self.instance.rider_capacity) or (len(route) >= 15):
                    if route:
                        self.rider_routes.append((rider_id, route.copy()))
                    route = []
                    current_load = 0.0
                    rider_id = (rider_id + 1) % n_riders

                route.append(c)
                current_load += customer.demand

            if route:
                self.rider_routes.append((rider_id, route.copy()))

    def decode(self):
        """Decode chromosome to calculate objectives (Strict Feasibility Logic)"""
        nodes = self.instance.nodes

        # Translated English comment
        uav_routes: List[List[int]] = []
        current: List[int] = []
        for nid in self.uav_sequence:
            if nid == 0:
                if current:
                    uav_routes.append(current)
                    current = []
            else:
                current.append(nid)
        if current:
            uav_routes.append(current)

        # Translated English comment
        total_uav_distance = 0.0
        total_uav_time = 0.0
        total_uav_emissions = 0.0
        endurance_violation = 0.0
        uav_used_count = 0

        for route in uav_routes:
            if not route:
                continue
            uav_used_count += 1

            prev = nodes[0]
            route_time = 0.0

            for nid in route:
                node = nodes[nid]
                dist = self._calculate_distance(prev, node)
                travel_time = dist / self.instance.uav_speed * 60.0

                total_uav_distance += dist
                total_uav_time += travel_time
                total_uav_emissions += dist * self.instance.uav_emission_factor

                route_time += travel_time

                if node.node_type == "restaurant":
                    route_time = max(route_time, node.preparation_time)
                    route_time += node.service_time
                else:
                    route_time += node.service_time

                prev = node

            # Return to depot
            back_dist = self._calculate_distance(prev, nodes[0])
            back_time = back_dist / self.instance.uav_speed * 60.0

            total_uav_distance += back_dist
            total_uav_time += back_time
            total_uav_emissions += back_dist * self.instance.uav_emission_factor

            route_time += back_time

            # Translated English comment
            if route_time > self.instance.uav_endurance:
                endurance_violation += (route_time - self.instance.uav_endurance)

        # Translated English comment
        total_rider_distance = 0.0
        total_rider_time = 0.0
        total_rider_emissions = 0.0
        max_completion_time = 0.0
        
        # Translated English comment
        time_window_violations = 0.0
        capacity_violations = 0.0 
        
        rider_used = set()

        for rider_id, route in self.rider_routes:
            if not route:
                continue

            # Translated English comment
            start_rendezvous = None
            for t, rid in self.rider_assignment.items():
                if rid == rider_id:
                    start_rendezvous = nodes[t]
                    break
            if start_rendezvous is None:
                start_rendezvous = nodes[0]

            prev = start_rendezvous
            current_time = 0.0
            current_load = 0.0
            rider_used.add(rider_id)

            for nid in route:
                node = nodes[nid]
                dist = self._calculate_distance(prev, node)
                travel_time = dist / self.instance.rider_speed * 60.0

                total_rider_distance += dist
                total_rider_time += travel_time
                total_rider_emissions += dist * self.instance.rider_emission_factor

                current_time += travel_time

                # Translated English comment
                if current_time > node.time_window[1]:
                    time_window_violations += (current_time - node.time_window[1])

                current_time = max(current_time, node.time_window[0])
                current_time += node.service_time

                current_load += node.demand
                prev = node
            
            # Translated English comment
            if current_load > self.instance.rider_capacity:
                capacity_violations += (current_load - self.instance.rider_capacity)

            max_completion_time = max(max_completion_time, current_time)

        # Translated English comment
        uav_cost = total_uav_distance * self.instance.uav_cost_per_km
        rider_cost = total_rider_distance * self.instance.rider_cost_per_km
        fixed_uav_cost = uav_used_count * self.instance.uav_fixed_cost
        fixed_rider_cost = len(rider_used) * self.instance.rider_fixed_cost
        total_cost = uav_cost + rider_cost + fixed_uav_cost + fixed_rider_cost

        makespan = max(total_uav_time, max_completion_time)
        total_emissions = total_uav_emissions + total_rider_emissions
        # Translated English comment
        service_penalty = time_window_violations * 10.0 

        self.objectives = [total_cost, makespan, total_emissions, service_penalty]

        # ----------constraint_violation ----------
        self.constraint_violation = 0.0
        self.constraint_violation += endurance_violation
        
        # self.constraint_violation += time_window_violations 
        # self.constraint_violation += capacity_violations 

        return self.objectives


    def _calculate_distance(self, node1: Node, node2: Node) -> float:
        return float(np.sqrt((node1.x - node2.x) ** 2 + (node1.y - node2.y) ** 2))

    def clone(self) -> "Chromosome":
        c = Chromosome(self.instance)
        c.uav_sequence = self.uav_sequence.copy()
        c.transfer_mapping = self.transfer_mapping.copy()
        c.rider_assignment = self.rider_assignment.copy()
        c.rider_routes = [(rid, route.copy()) for rid, route in self.rider_routes]
        c.objectives = self.objectives.copy()
        c.constraint_violation = self.constraint_violation
        c.rank = self.rank
        c.crowding_distance = self.crowding_distance
        return c

    def mutate(self, swap_prob=0.1, transfer_prob=0.05, rider_prob=0.1, relocate_prob=0.05):
        """Mutation operators (paper-consistent for multi-UAV):
        - mutate restaurant order / assignment across UAV routes
        - keep depot separators (0) meaningful
        - rebuild UAV sequence as (restaurant, rendezvous) pairs
        """
        nodes = self.instance.nodes

        def extract_restaurant_routes(seq: List[int]) -> List[List[int]]:
            routes: List[List[int]] = []
            cur: List[int] = []
            for nid in seq:
                if nid == 0:
                    if cur:
                        routes.append(cur)
                        cur = []
                else:
                    if nodes[nid].node_type == "restaurant":
                        cur.append(nid)
            if cur:
                routes.append(cur)
            return routes

        def rebuild_sequence(rest_routes: List[List[int]]) -> List[int]:
            seq = [0]
            for rr in rest_routes:
                if not rr:
                    continue
                for r in rr:
                    seq.append(r)
                    seq.append(self.transfer_mapping.get(r, 0))
                seq.append(0)
            if seq[-1] != 0:
                seq.append(0)
            return seq

        # 1) Transfer mapping mutation
        if random.random() < transfer_prob:
            restaurants = list(self.transfer_mapping.keys())
            rendezvous = [n.node_id for n in nodes.values() if n.node_type == "rendezvous"]
            if restaurants and rendezvous:
                r = random.choice(restaurants)
                self.transfer_mapping[r] = random.choice(rendezvous)

        # 2) UAV restaurant-level mutation: swap + relocate
        rest_routes = extract_restaurant_routes(self.uav_sequence)

        if rest_routes and random.random() < swap_prob:
            pos = []
            for i, rr in enumerate(rest_routes):
                for j in range(len(rr)):
                    pos.append((i, j))
            if len(pos) >= 2:
                (ri1, rj1), (ri2, rj2) = random.sample(pos, 2)
                rest_routes[ri1][rj1], rest_routes[ri2][rj2] = rest_routes[ri2][rj2], rest_routes[ri1][rj1]

        if len(rest_routes) >= 2 and random.random() < relocate_prob:
            src, dst = random.sample(range(len(rest_routes)), 2)
            if rest_routes[src]:
                idx = random.randrange(len(rest_routes[src]))
                r = rest_routes[src].pop(idx)
                ins = random.randrange(len(rest_routes[dst]) + 1)
                rest_routes[dst].insert(ins, r)
                rest_routes = [rr for rr in rest_routes if rr]

        self.uav_sequence = rebuild_sequence(rest_routes) if rest_routes else [0, 0]

        # 3) Rider route mutation
        if self.rider_routes and random.random() < rider_prob:
            route_idx = random.randint(0, len(self.rider_routes) - 1)
            rid, route = self.rider_routes[route_idx]
            if len(route) > 1:
                i, j = random.sample(range(len(route)), 2)
                route[i], route[j] = route[j], route[i]
                self.rider_routes[route_idx] = (rid, route)


# ==================== Enhanced NSGA-II Algorithm ====================

class ENSGAII:
    """Enhanced NSGA-II implementation for CUDRP"""

    def __init__(self, instance: Instance, pop_size: int = 100, max_gen: int = 300):
        self.instance = instance
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.population: List[Chromosome] = []
        self.offspring: List[Chromosome] = []
        self.archive: List[Chromosome] = []
        self.best_front_history: List[List[Chromosome]] = []
        self.enable_local_search = False  # manual switch
        self.ls_start_gen_ratio = 0.95  
        self.ls_prob = 0.05
    def initialize_population(self):
        self.population = []
        n_greedy = int(self.pop_size * 0.1)#0.3

        for _ in range(n_greedy):
            chrom = Chromosome(self.instance)
            self._initialize_greedy(chrom)
            chrom.decode()
            self.population.append(chrom)

        for _ in range(self.pop_size - n_greedy):
            chrom = Chromosome(self.instance)
            chrom.initialize_random()
            chrom.decode()
            self.population.append(chrom)

    def _initialize_greedy(self, chrom: Chromosome):
        """Greedy init (multi-UAV):
        - assign each restaurant to nearest rendezvous
        - split restaurants into multiple routes
        - NN order inside each route
        """
        nodes = self.instance.nodes
        restaurants = [n.node_id for n in nodes.values() if n.node_type == "restaurant"]
        rendezvous = [n.node_id for n in nodes.values() if n.node_type == "rendezvous"]
        customers = [n.node_id for n in nodes.values() if n.node_type == "customer"]

        if not restaurants:
            chrom.uav_sequence = [0, 0]
            chrom.transfer_mapping = {}
            chrom.rider_assignment = {}
            chrom.rider_routes = []
            return

        # 1) restaurant -> nearest rendezvous
        chrom.transfer_mapping = {}
        if rendezvous:
            for r in restaurants:
                r_node = nodes[r]
                nearest_t = min(rendezvous, key=lambda t: self._distance(r_node, nodes[t]))
                chrom.transfer_mapping[r] = nearest_t
        else:
            for r in restaurants:
                chrom.transfer_mapping[r] = 0

        # 2) #UAVs
        max_uavs = min(10, max(1, len(restaurants) // 6 + 1))
        n_uavs = min(max_uavs, max(1, len(restaurants) // 5 + 1))

        # 3) split by angle (fast clustering)
        def angle_of(rid: int) -> float:
            return float(np.arctan2(nodes[rid].y, nodes[rid].x))

        restaurants_sorted = sorted(restaurants, key=angle_of)

        chunks = [[] for _ in range(n_uavs)]
        for idx, r in enumerate(restaurants_sorted):
            chunks[idx % n_uavs].append(r)

        restaurant_routes: List[List[int]] = []
        for chunk in chunks:
            if not chunk:
                continue
            unvisited = chunk.copy()
            route: List[int] = []
            last = nodes[0]
            while unvisited:
                nxt = min(unvisited, key=lambda rid: self._distance(last, nodes[rid]))
                route.append(nxt)
                last = nodes[nxt]
                unvisited.remove(nxt)
            restaurant_routes.append(route)

        seq = [0]
        for rr in restaurant_routes:
            for r in rr:
                seq.append(r)
                seq.append(chrom.transfer_mapping.get(r, 0))
            seq.append(0)
        if seq[-1] != 0:
            seq.append(0)
        chrom.uav_sequence = seq

        # 4) rider side (minimal heuristic)
        chrom.rider_assignment = {}
        chrom.rider_routes = []
        if rendezvous and customers:
            n_riders = min(len(customers) // 8 + 1, 6)
            for t in rendezvous:
                chrom.rider_assignment[t] = random.randint(0, n_riders - 1)

            for t in rendezvous:
                assigned_customers = []
                for c in customers:
                    nearest_rt = min(rendezvous, key=lambda rt: self._distance(nodes[c], nodes[rt]))
                    if nearest_rt == t:
                        assigned_customers.append(c)
                if assigned_customers:
                    routes = self._savings_algorithm(assigned_customers, nodes[t])
                    for i, route in enumerate(routes[:n_riders]):
                        chrom.rider_routes.append((i, route))

    def _distance(self, node1: Node, node2: Node) -> float:
        return float(np.sqrt((node1.x - node2.x) ** 2 + (node1.y - node2.y) ** 2))

    def _savings_algorithm(self, customers: List[int], depot: Node) -> List[List[int]]:
        if not customers:
            return []
        nodes = self.instance.nodes
        routes: List[List[int]] = [[c] for c in customers]

        savings = []
        for i in range(len(customers)):
            for j in range(i + 1, len(customers)):
                ci = nodes[customers[i]]
                cj = nodes[customers[j]]
                saving = self._distance(depot, ci) + self._distance(depot, cj) - self._distance(ci, cj)
                savings.append((saving, i, j))
        savings.sort(reverse=True, key=lambda x: x[0])

        for _, i, j in savings:
            route_i = next((r for r in routes if customers[i] in r), None)
            route_j = next((r for r in routes if customers[j] in r), None)
            if route_i is not route_j and route_i and route_j:
                total_demand = sum(nodes[c].demand for c in route_i) + sum(nodes[c].demand for c in route_j)
                if total_demand <= self.instance.rider_capacity:
                    routes.remove(route_i)
                    routes.remove(route_j)
                    routes.append(route_i + route_j)
        return routes

    def non_dominated_sort(self, population: List[Chromosome]) -> List[List[Chromosome]]:
        fronts: List[List[Chromosome]] = []
        n = len(population)
        domination_counts = [0] * n
        dominated = [[] for _ in range(n)]
        front_indices: List[List[int]] = [[]]

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if self._dominates(population[i], population[j]):
                    dominated[i].append(j)
                elif self._dominates(population[j], population[i]):
                    domination_counts[i] += 1
            if domination_counts[i] == 0:
                population[i].rank = 0
                front_indices[0].append(i)

        current_front = 0
        while front_indices[current_front]:
            next_front = []
            for i in front_indices[current_front]:
                for j in dominated[i]:
                    domination_counts[j] -= 1
                    if domination_counts[j] == 0:
                        population[j].rank = current_front + 1
                        next_front.append(j)
            current_front += 1
            if next_front:
                front_indices.append(next_front)
            else:
                break

        for idxs in front_indices:
            fronts.append([population[i] for i in idxs])
        return fronts

    def _dominates(self, a: Chromosome, b: Chromosome) -> bool:
        if a.constraint_violation > 0 and b.constraint_violation > 0:
            return a.constraint_violation < b.constraint_violation
        elif a.constraint_violation > 0:
            return False
        elif b.constraint_violation > 0:
            return True

        better_in_any = False
        for i in range(4):
            if a.objectives[i] > b.objectives[i]:
                return False
            if a.objectives[i] < b.objectives[i]:
                better_in_any = True
        return better_in_any

    def calculate_crowding_distance(self, front: List[Chromosome]):
        if not front:
            return
        for c in front:
            c.crowding_distance = 0.0

        m = 4
        n = len(front)
        for obj in range(m):
            front.sort(key=lambda x: x.objectives[obj])
            front[0].crowding_distance = float("inf")
            front[-1].crowding_distance = float("inf")
            fmin = front[0].objectives[obj]
            fmax = front[-1].objectives[obj]
            if fmax - fmin > 1e-10:
                for i in range(1, n - 1):
                    front[i].crowding_distance += (front[i + 1].objectives[obj] - front[i - 1].objectives[obj]) / (fmax - fmin)

    def selection(self, population: List[Chromosome]) -> List[Chromosome]:
        selected = []
        n = len(population)
        for _ in range(self.pop_size):
            i, j = random.sample(range(n), 2)
            a, b = population[i], population[j]
            if a.rank < b.rank:
                selected.append(a)
            elif a.rank > b.rank:
                selected.append(b)
            else:
                selected.append(a if a.crowding_distance > b.crowding_distance else b)
        return selected

    def crossover(self, parent1: Chromosome, parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        """Crossover (multi-UAV):
        - OX on unique restaurant permutation
        - inherit route sizes
        - rebuild as (restaurant, transfer) pairs + depot separators
        """
        nodes = self.instance.nodes

        def extract_rest_routes(seq: List[int]) -> List[List[int]]:
            routes = []
            cur = []
            for nid in seq:
                if nid == 0:
                    if cur:
                        routes.append(cur)
                        cur = []
                else:
                    if nodes[nid].node_type == "restaurant":
                        cur.append(nid)
            if cur:
                routes.append(cur)
            return routes

        def flatten(routes: List[List[int]]) -> List[int]:
            out = []
            for rr in routes:
                out.extend(rr)
            return out

        def ox(p1: List[int], p2: List[int]) -> List[int]:
            n = len(p1)
            if n <= 2:
                return p1.copy()
            a = random.randint(0, n - 2)
            b = random.randint(a + 1, n - 1)
            child = [None] * n
            child[a:b] = p1[a:b]
            fill = [x for x in p2 if x not in child[a:b]]
            k = 0
            for i in range(n):
                if child[i] is None:
                    child[i] = fill[k]
                    k += 1
            return child

        def split_by_sizes(perm: List[int], sizes: List[int]) -> List[List[int]]:
            routes = []
            idx = 0
            for s in sizes:
                if idx >= len(perm):
                    break
                routes.append(perm[idx:idx + s])
                idx += s
            if idx < len(perm):
                if routes:
                    routes[-1].extend(perm[idx:])
                else:
                    routes.append(perm[idx:])
            return [rr for rr in routes if rr]

        def rebuild(rest_routes: List[List[int]], transfer_mapping: Dict[int, int]) -> List[int]:
            seq = [0]
            for rr in rest_routes:
                for r in rr:
                    seq.append(r)
                    seq.append(transfer_mapping.get(r, 0))
                seq.append(0)
            if seq[-1] != 0:
                seq.append(0)
            return seq

        p1_routes = extract_rest_routes(parent1.uav_sequence)
        p2_routes = extract_rest_routes(parent2.uav_sequence)
        p1_perm = flatten(p1_routes)
        p2_perm = flatten(p2_routes)

        if not p1_perm or not p2_perm or len(p1_perm) != len(p2_perm):
            return parent1.clone(), parent2.clone()

        child1 = Chromosome(self.instance)
        child2 = Chromosome(self.instance)

        # transfer mapping crossover (uniform)
        child1.transfer_mapping = {}
        child2.transfer_mapping = {}
        for r in parent1.transfer_mapping.keys():
            if random.random() < 0.5:
                child1.transfer_mapping[r] = parent1.transfer_mapping[r]
                child2.transfer_mapping[r] = parent2.transfer_mapping.get(r, parent1.transfer_mapping[r])
            else:
                child1.transfer_mapping[r] = parent2.transfer_mapping.get(r, parent1.transfer_mapping[r])
                child2.transfer_mapping[r] = parent1.transfer_mapping[r]

        c1_perm = ox(p1_perm, p2_perm)
        c2_perm = ox(p2_perm, p1_perm)

        p1_sizes = [len(rr) for rr in p1_routes if rr] or [len(c1_perm)]
        p2_sizes = [len(rr) for rr in p2_routes if rr] or [len(c2_perm)]

        c1_routes = split_by_sizes(c1_perm, p1_sizes)
        c2_routes = split_by_sizes(c2_perm, p2_sizes)

        child1.uav_sequence = rebuild(c1_routes, child1.transfer_mapping)
        child2.uav_sequence = rebuild(c2_routes, child2.transfer_mapping)

        # rider parts inherit (simple)
        child1.rider_assignment = parent1.rider_assignment.copy()
        child2.rider_assignment = parent2.rider_assignment.copy()
        child1.rider_routes = [(rid, route.copy()) for rid, route in parent1.rider_routes]
        child2.rider_routes = [(rid, route.copy()) for rid, route in parent2.rider_routes]

        return child1, child2

    def mutation(self, chrom: Chromosome):
        """Apply mutation operators"""
        nodes = self.instance.nodes

        def extract_rest_routes(seq: List[int]) -> List[List[int]]:
            routes = []
            cur = []
            for nid in seq:
                if nid == 0:
                    if cur:
                        routes.append(cur)
                        cur = []
                else:
                    if nodes[nid].node_type == "restaurant":
                        cur.append(nid)
            if cur:
                routes.append(cur)
            return routes

        def rebuild(rest_routes: List[List[int]]) -> List[int]:
            seq = [0]
            for rr in rest_routes:
                for r in rr:
                    seq.append(r)
                    seq.append(chrom.transfer_mapping.get(r, 0))
                seq.append(0)
            if seq[-1] != 0:
                seq.append(0)
            return seq

        rest_routes = extract_rest_routes(chrom.uav_sequence)
        if not rest_routes:
            return

        # swap
        if random.random() < 0.25:#0.1
            pos = []
            for i, rr in enumerate(rest_routes):
                for j in range(len(rr)):
                    pos.append((i, j))
            if len(pos) >= 2:
                (a, b), (c, d) = random.sample(pos, 2)
                rest_routes[a][b], rest_routes[c][d] = rest_routes[c][d], rest_routes[a][b]

        # relocate
        if len(rest_routes) >= 2 and random.random() < 0.15:#0.05
            src, dst = random.sample(range(len(rest_routes)), 2)
            if rest_routes[src]:
                idx = random.randrange(len(rest_routes[src]))
                r = rest_routes[src].pop(idx)
                ins = random.randrange(len(rest_routes[dst]) + 1)
                rest_routes[dst].insert(ins, r)
                rest_routes = [rr for rr in rest_routes if rr]

        chrom.uav_sequence = rebuild(rest_routes)

        # transfer remap
        if random.random() < 0.2 :#0.05
            restaurants = list(chrom.transfer_mapping.keys())
            rendezvous = [n.node_id for n in nodes.values() if n.node_type == "rendezvous"]
            if restaurants and rendezvous:
                r = random.choice(restaurants)
                chrom.transfer_mapping[r] = random.choice(rendezvous)
                chrom.uav_sequence = rebuild(rest_routes)

        # rider swap
        if chrom.rider_routes and random.random() < 0.2:#0.1
            idx = random.randint(0, len(chrom.rider_routes) - 1)
            rid, route = chrom.rider_routes[idx]
            if len(route) > 1:
                i, j = random.sample(range(len(route)), 2)
                route[i], route[j] = route[j], route[i]
                chrom.rider_routes[idx] = (rid, route)

    def local_search(self, chrom: Chromosome):
        self._two_opt_uav(chrom)
        self._relocation_rider(chrom)

    def _two_opt_uav(self, chrom: Chromosome, max_trials: int = 60):
        if len(chrom.uav_sequence) < 5:
            return

        best_seq = chrom.uav_sequence.copy()
        best_obj = chrom.objectives[0]
        n = len(chrom.uav_sequence)

        trials = 0
        while trials < max_trials:
            i = random.randint(1, n - 4)
            j = random.randint(i + 2, n - 2)
            new_seq = chrom.uav_sequence[:i] + list(reversed(chrom.uav_sequence[i:j])) + chrom.uav_sequence[j:]

            temp = Chromosome(self.instance)
            temp.uav_sequence = new_seq
            temp.transfer_mapping = chrom.transfer_mapping.copy()
            temp.rider_assignment = chrom.rider_assignment.copy()
            temp.rider_routes = [(rid, route.copy()) for rid, route in chrom.rider_routes]
            temp.decode()

            if temp.constraint_violation == 0 and temp.objectives[0] < best_obj:
                best_seq, best_obj = new_seq, temp.objectives[0]
                break
            trials += 1

        chrom.uav_sequence = best_seq

    def _relocation_rider(self, chrom: Chromosome):
        if len(chrom.rider_routes) < 2:
            return

        improved = True
        while improved:
            improved = False
            for i in range(len(chrom.rider_routes)):
                rider_id1, route1 = chrom.rider_routes[i]
                if not route1:
                    continue
                for customer_idx in range(len(route1)):
                    for j in range(len(chrom.rider_routes)):
                        if i == j:
                            continue
                        rider_id2, route2 = chrom.rider_routes[j]
                        customer = route1[customer_idx]
                        new_route2 = route2 + [customer]

                        total_demand = sum(self.instance.nodes[c].demand for c in new_route2)
                        if total_demand <= self.instance.rider_capacity:
                            new_route1 = route1[:customer_idx] + route1[customer_idx + 1:]

                            temp = Chromosome(self.instance)
                            temp.uav_sequence = chrom.uav_sequence.copy()
                            temp.transfer_mapping = chrom.transfer_mapping.copy()
                            temp.rider_assignment = chrom.rider_assignment.copy()
                            temp.rider_routes = [(rider_id1, new_route1.copy()), (rider_id2, new_route2.copy())]
                            for k, (rid, route) in enumerate(chrom.rider_routes):
                                if k != i and k != j:
                                    temp.rider_routes.append((rid, route.copy()))
                            temp.decode()

                            if temp.objectives[0] < chrom.objectives[0] and temp.constraint_violation == 0:
                                chrom.rider_routes[i] = (rider_id1, new_route1)
                                chrom.rider_routes[j] = (rider_id2, new_route2)
                                chrom.decode()
                                improved = True
                                break
                    if improved:
                        break
                if improved:
                    break

    def run(self):
        print(f"Starting E-NSGA-II with population size {self.pop_size}, max generations {self.max_gen}")
        self.initialize_population()

        for gen in range(self.max_gen):
            fronts = self.non_dominated_sort(self.population)
            for f in fronts:
                self.calculate_crowding_distance(f)
            if fronts:
                self.best_front_history.append(fronts[0])

            selected = self.selection(self.population)

            self.offspring = []
            for i in range(0, len(selected), 2):
                if i + 1 < len(selected):
                    p1, p2 = selected[i], selected[i + 1]
                    c1, c2 = self.crossover(p1, p2)
                    self.mutation(c1)
                    self.mutation(c2)
                    # =================================================
                    # Translated English comment
                    # Translated English comment
                    # =================================================
                    if self.enable_local_search and gen > self.max_gen * self.ls_start_gen_ratio and random.random() < self.ls_prob:
                        self.local_search(c1)
                        self.local_search(c2)
                    # =================================================

                    c1.decode()
                    c2.decode()
                    self.offspring.extend([c1, c2])

            combined = self.population + self.offspring
            fronts = self.non_dominated_sort(combined)

            next_pop: List[Chromosome] = []
            front_idx = 0

            while front_idx < len(fronts) and len(next_pop) + len(fronts[front_idx]) <= self.pop_size:
                self.calculate_crowding_distance(fronts[front_idx])
                next_pop.extend(fronts[front_idx])
                front_idx += 1

            if len(next_pop) < self.pop_size and front_idx < len(fronts):
                remaining = self.pop_size - len(next_pop)
                self.calculate_crowding_distance(fronts[front_idx])
                fronts[front_idx].sort(key=lambda x: x.crowding_distance, reverse=True)
                next_pop.extend(fronts[front_idx][:remaining])

            self.population = next_pop

            # Update archive
            if fronts:
                for sol in fronts[0]:
                    if sol.constraint_violation == 0:
                        dominated = False
                        for arch in self.archive[:]:
                            if self._dominates(arch, sol):
                                dominated = True
                                break
                            elif self._dominates(sol, arch):
                                self.archive.remove(arch)
                        if (not dominated) and (sol not in self.archive):
                            self.archive.append(sol)

            self._adaptive_parameters(gen)

            # Safe progress print
            if fronts and fronts[0]:
                feasible_costs = [s.objectives[0] for s in fronts[0] if s.constraint_violation == 0]
                if feasible_costs:
                    print(f"Generation {gen+1}/{self.max_gen}, Best Feasible Cost: {min(feasible_costs):.2f}, Archive Size: {len(self.archive)}")
                else:
                    min_violation = min(s.constraint_violation for s in fronts[0])
                    print(f"Generation {gen+1}/{self.max_gen}, No feasible solution yet. Min Violation: {min_violation:.2f}, Archive Size: {len(self.archive)}")

        fronts = self.non_dominated_sort(self.population)
        return fronts[0] if fronts else []

    def _adaptive_parameters(self, gen: int):
        pass


# ==================== Benchmark Algorithms ====================

class NSGAII(ENSGAII):
    """Standard NSGA-II (inherits ENSGAII utilities, but no local-search/adaptive)"""

    def run(self):
        print(f"Starting NSGA-II with population size {self.pop_size}, max generations {self.max_gen}")

        self.population = []
        for _ in range(self.pop_size):
            chrom = Chromosome(self.instance)
            chrom.initialize_random()
            chrom.decode()
            self.population.append(chrom)

        for gen in range(self.max_gen):
            fronts = self.non_dominated_sort(self.population)
            for f in fronts:
                self.calculate_crowding_distance(f)
            if fronts:
                self.best_front_history.append(fronts[0])

            selected = self.selection(self.population)

            self.offspring = []
            for i in range(0, len(selected), 2):
                if i + 1 < len(selected):
                    p1, p2 = selected[i], selected[i + 1]
                    c1, c2 = self.crossover(p1, p2)

                    if random.random() < 0.1:
                        self.mutation(c1)
                    if random.random() < 0.1:
                        self.mutation(c2)

                    c1.decode()
                    c2.decode()
                    self.offspring.extend([c1, c2])

            combined = self.population + self.offspring
            fronts = self.non_dominated_sort(combined)

            next_pop: List[Chromosome] = []
            front_idx = 0

            while front_idx < len(fronts) and len(next_pop) + len(fronts[front_idx]) <= self.pop_size:
                self.calculate_crowding_distance(fronts[front_idx])
                next_pop.extend(fronts[front_idx])
                front_idx += 1

            if len(next_pop) < self.pop_size and front_idx < len(fronts):
                remaining = self.pop_size - len(next_pop)
                self.calculate_crowding_distance(fronts[front_idx])
                fronts[front_idx].sort(key=lambda x: x.crowding_distance, reverse=True)
                next_pop.extend(fronts[front_idx][:remaining])

            self.population = next_pop

            if (gen + 1) % 50 == 0 and fronts and fronts[0]:
                feasible_costs = [s.objectives[0] for s in fronts[0] if s.constraint_violation == 0]
                if feasible_costs:
                    print(f"Generation {gen+1}/{self.max_gen}, Best Feasible Cost: {min(feasible_costs):.2f}")
                else:
                    min_violation = min(s.constraint_violation for s in fronts[0])
                    print(f"Generation {gen+1}/{self.max_gen}, No feasible solution yet. Min Violation: {min_violation:.2f}")

        fronts = self.non_dominated_sort(self.population)
        return fronts[0] if fronts else []


class MOPSO:
    """Multi-Objective Particle Swarm Optimization"""

    def __init__(self, instance: Instance, pop_size: int = 100, max_gen: int = 300):
        self.instance = instance
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.particles = []
        self.archive: List[Chromosome] = []
        self.best_front_history: List[List[Chromosome]] = []

    def run(self):
        print(f"Starting MOPSO with population size {self.pop_size}, max generations {self.max_gen}")
        self._initialize_particles()

        for gen in range(self.max_gen):
            for particle in self.particles:
                self._update_particle(particle)
                particle["chromosome"].decode()

            self._update_archive()

            if self.archive:
                self.best_front_history.append(self.archive.copy())

            if (gen + 1) % 50 == 0:
                if self.archive:
                    best_cost = min(sol.objectives[0] for sol in self.archive)
                    print(f"Generation {gen+1}/{self.max_gen}, Best Cost: {best_cost:.2f}, Archive Size: {len(self.archive)}")

        return self.archive

    def _initialize_particles(self):
        self.particles = []
        for _ in range(self.pop_size):
            chrom = Chromosome(self.instance)
            chrom.initialize_random()
            chrom.decode()
            particle = {
                "chromosome": chrom,
                "velocity": np.random.uniform(-1, 1, 4),
                "best_position": chrom.clone(),
                "best_objectives": chrom.objectives.copy(),
            }
            self.particles.append(particle)

    def _update_particle(self, particle: dict):
        chrom = particle["chromosome"]
        velocity = particle["velocity"]

        w, c1, c2 = 0.4, 1.5, 1.5

        if self.archive:
            gbest = random.choice(self.archive)
            gbest_obj = gbest.objectives
        else:
            gbest_obj = chrom.objectives

        r1, r2 = np.random.random(2)
        velocity = (
            w * velocity
            + c1 * r1 * (np.array(particle["best_objectives"]) - np.array(chrom.objectives))
            + c2 * r2 * (np.array(gbest_obj) - np.array(chrom.objectives))
        )
        velocity = np.clip(velocity, -2, 2)
        particle["velocity"] = velocity

        if np.linalg.norm(velocity) > 1.0:
            chrom.mutate()

        if self._dominates(chrom, particle["best_position"]):
            particle["best_position"] = chrom.clone()
            particle["best_objectives"] = chrom.objectives.copy()

    def _update_archive(self):
        """Update external archive (constraint-aware) with SNAPSHOT clones.
        Fixes:
        1) Store CLONES in archive to avoid later particle updates mutating archived solutions.
        2) Deduplicate solutions to avoid a degenerate archive (e.g., many identical points -> Spread/NNS ~ 0).
        3) If no feasible solutions exist, keep a diverse set of least-violation solutions
        so the swarm still has guidance (archive not empty).
        """
        max_archive = 50

        # candidates = current particles + existing archive (continuity)
        candidates = [p["chromosome"] for p in self.particles] + list(self.archive)
        if not candidates:
            self.archive = []
            return

        # ---------- helper: deduplicate by (violation + objectives) ----------
        def dedup(pool):
            seen = set()
            out = []
            for s in pool:
                vio = float(getattr(s, "constraint_violation", 0.0))
                objs = getattr(s, "objectives", [])
                if not objs or len(objs) < 4:
                    continue
                key = (round(vio, 8),) + tuple(round(float(x), 8) for x in objs[:4])
                if key not in seen:
                    seen.add(key)
                    out.append(s)
            return out

        # ---------- helper: crowding distance on a set ----------
        def calc_crowding(front):
            if not front:
                return
            for s in front:
                s.crowding_distance = 0.0
            m = len(front[0].objectives)

            for obj_idx in range(m):
                front.sort(key=lambda x: x.objectives[obj_idx])
                front[0].crowding_distance = float("inf")
                front[-1].crowding_distance = float("inf")

                obj_min = front[0].objectives[obj_idx]
                obj_max = front[-1].objectives[obj_idx]
                denom = obj_max - obj_min
                if denom <= 1e-12:
                    continue

                for i in range(1, len(front) - 1):
                    front[i].crowding_distance += (
                        (front[i + 1].objectives[obj_idx] - front[i - 1].objectives[obj_idx]) / denom
                    )

        # ---------- helper: non-dominated set under your _dominates ----------
        def get_nondominated(pool):
            nd = []
            for sol in pool:
                dominated = False
                for other in pool:
                    if other is sol:
                        continue
                    if self._dominates(other, sol):
                        dominated = True
                        break
                if not dominated:
                    nd.append(sol)
            return nd

        # split feasible / infeasible + dedup
        feasible = dedup([s for s in candidates if float(getattr(s, "constraint_violation", 0.0)) == 0.0])
        infeasible = dedup([s for s in candidates if float(getattr(s, "constraint_violation", 0.0)) > 0.0])

        # ---------- case A: there are feasible solutions ----------
        if feasible:
            nd = get_nondominated(feasible)

            if len(nd) > max_archive:
                calc_crowding(nd)
                nd.sort(key=lambda x: x.crowding_distance, reverse=True)
                nd = nd[:max_archive]

            # IMPORTANT: store snapshot clones
            self.archive = [s.clone() for s in nd]
            return

        # ---------- case B: no feasible solutions ----------
        if not infeasible:
            self.archive = []
            return

        infeasible.sort(key=lambda x: float(x.constraint_violation))
        pool = infeasible[:max_archive]

        calc_crowding(pool)
        pool.sort(key=lambda x: x.crowding_distance, reverse=True)

        # IMPORTANT: store snapshot clones
        self.archive = [s.clone() for s in pool[:max_archive]]


    def _dominates(self, a: Chromosome, b: Chromosome) -> bool:
        if a.constraint_violation > 0 and b.constraint_violation > 0:
            return a.constraint_violation < b.constraint_violation
        elif a.constraint_violation > 0:
            return False
        elif b.constraint_violation > 0:
            return True

        better_in_any = False
        for i in range(4):
            if a.objectives[i] > b.objectives[i]:
                return False
            if a.objectives[i] < b.objectives[i]:
                better_in_any = True
        return better_in_any


# ==================== Experiment Runner ====================

class ExperimentRunner:
    """Runs computational experiments and generates results"""

    def __init__(self):
        self.results = {}
        self.convergence_data = {}
        self.runtime_data = {}
        self.sensitivity_data = {}

    # ----------------------------
    # Quality indicator utilities
    # ----------------------------

    @staticmethod
    def _pareto_nondominated(points: np.ndarray) -> np.ndarray:
        """Return nondominated subset of points (minimization). points: (N,M)"""
        if points.size == 0:
            return points
        n = points.shape[0]
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            if not keep[i]:
                continue
            for j in range(n):
                if i == j or not keep[j]:
                    continue
                # j dominates i if all <= and any <
                if np.all(points[j] <= points[i]) and np.any(points[j] < points[i]):
                    keep[i] = False
                    break
        return points[keep]

    @staticmethod
    def _normalize_points(pts: np.ndarray, obj_min: np.ndarray, obj_range: np.ndarray, ref: float) -> np.ndarray:
        pts_norm = (pts - obj_min) / obj_range
        pts_norm = np.clip(pts_norm, 0.0, ref)
        return pts_norm

    @staticmethod
    def _hv_mc_normalized(points_norm: np.ndarray, samples: np.ndarray) -> float:
        """Monte Carlo HV in normalized space [0,ref]^M. Minimization."""
        if points_norm.size == 0:
            return 0.0
        dominated = np.zeros(samples.shape[0], dtype=bool)
        for p in points_norm:
            dominated |= np.all(samples >= p, axis=1)
            if dominated.all():
                break
        return float(dominated.mean())

    @staticmethod
    def _igd(approx: np.ndarray, ref_set: np.ndarray) -> float:
        """IGD: mean distance from each reference point to nearest approx point (lower is better)."""
        if approx.size == 0 or ref_set.size == 0:
            return float("nan")
        # compute distances (|ref| x |approx|)
        d = np.linalg.norm(ref_set[:, None, :] - approx[None, :, :], axis=2)
        return float(np.mean(np.min(d, axis=1)))

    @staticmethod
    def _nns(approx: np.ndarray) -> float:
        """Nearest-neighbor spacing (NNS): std of nearest-neighbor distances (lower is better).
        - Remove duplicates to avoid 0-distance artifacts.
        - Require enough UNIQUE points; otherwise return NaN to avoid fake '0'.
        """
        if approx is None or np.asarray(approx).size == 0:
            return float("nan")

        A = np.unique(np.asarray(approx, dtype=float), axis=0)
        if A.shape[0] < 3:
            return float("nan")

        d = np.linalg.norm(A[:, None, :] - A[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        nn = np.min(d, axis=1)

        if not np.isfinite(nn).all():
            return float("nan")

        return float(np.std(nn))


    @staticmethod
    def _spread_delta(approx: np.ndarray, ref_set: np.ndarray) -> float:
        """Deb's Spread (Delta), computed in normalized objective space (minimization).
        Notes:
        - If there are too few UNIQUE points, Spread is not meaningful -> return NaN
        so the curve will break (instead of producing fake '0 = best').
        - Remove duplicate points to avoid 0-distance artifacts.
        """
        if approx is None or np.asarray(approx).size == 0:
            return float("nan")

        A = np.unique(np.asarray(approx, dtype=float), axis=0)
        # at least 3 points for meaningful spread
        if A.shape[0] < 3:
            return float("nan")

        # sort by first objective
        S = A[np.argsort(A[:, 0])]

        d = np.linalg.norm(S[1:] - S[:-1], axis=1)
        d_bar = float(np.mean(d))
        eps = 1e-12
        if d_bar <= eps:
            # degenerate
            return float("nan")

        # extremes from reference set (fallback to approx extremes)
        if ref_set is not None and np.asarray(ref_set).size > 0:
            R = np.unique(np.asarray(ref_set, dtype=float), axis=0)
            R = R[np.argsort(R[:, 0])]
            e1, e2 = R[0], R[-1]
        else:
            e1, e2 = S[0], S[-1]

        d_f = float(np.linalg.norm(S[0] - e1))
        d_l = float(np.linalg.norm(S[-1] - e2))

        delta = (d_f + d_l + float(np.sum(np.abs(d - d_bar)))) / (d_f + d_l + (len(S) - 1) * d_bar + eps)
        return float(delta)

    # ============================
    # Convergence Experiment
    # ============================

    def run_convergence_experiment(self):
        """Run experiment for Figure 1 + indicators: HV / IGD / Spread / NNS"""
        print("\n" + "=" * 60)
        print("Running Convergence Experiment (Figure 1 + IGD/Spread/NNS)")
        print("=" * 60)
        # Translated English comment
        # Translated English comment
        # Translated English comment
        random.seed(42)
        np.random.seed(42)

        generator = InstanceGenerator()
        instance = generator.generate_instance("large", 7)  # Instance l-07
        # Translated English comment
        # Translated English comment
        e_nsgaii = ENSGAII(instance, pop_size=120, max_gen=300)
        e_nsgaii.enable_local_search = False  # Translated English comment
        algorithms = {
            Algorithm.E_NSGA_II: e_nsgaii   ,  # Translated English comment
            Algorithm.NSGA_II: NSGAII(instance, pop_size=120, max_gen=300),  # Translated English comment
            Algorithm.MOPSO: MOPSO(instance, pop_size=120, max_gen=300),
        }

        # 1) Run all algorithms first, collect histories
        run_records: Dict[Algorithm, Dict[str, Any]] = {}
        for alg_name, algorithm in algorithms.items():
            print(f"\nRunning {alg_name.value}...")
            start_time = time.time()
            _ = algorithm.run()
            runtime = time.time() - start_time
            history = getattr(algorithm, "best_front_history", []) or []
            run_records[alg_name] = {"runtime": runtime, "history": history}

        # 2) Global normalization range across all feasible solutions in histories
        all_objs = []
        for rec in run_records.values():
            for front in rec["history"]:
                if not front:
                    continue
                for sol in front:
                    if getattr(sol, "constraint_violation", 0.0) == 0:
                        all_objs.append(sol.objectives)

        if len(all_objs) == 0:
            obj_min = np.zeros(4, dtype=float)
            obj_max = np.ones(4, dtype=float)
        else:
            all_objs = np.asarray(all_objs, dtype=float)
            obj_min = np.min(all_objs, axis=0)
            obj_max = np.max(all_objs, axis=0)

        obj_range = obj_max - obj_min
        obj_range[obj_range < 1e-12] = 1.0

        # 3) Reference box in normalized space
        ref = 1.1
        ref_point = np.full(4, ref, dtype=float)

        # Fixed MC samples inside [0, ref]^4
        hv_samples = 3000
        rng = np.random.default_rng(42)
        samples = rng.random((hv_samples, 4)) * ref_point

        # 4) Build reference Pareto set for IGD (union of final fronts across algorithms, nondominated)
        final_pts = []
        for alg_name, rec in run_records.items():
            history = rec["history"]
            if not history:
                continue
            last_front = history[-1] if history[-1] else []
            for sol in last_front:
                if getattr(sol, "constraint_violation", 0.0) == 0:
                    final_pts.append(sol.objectives)
        final_pts = np.asarray(final_pts, dtype=float) if len(final_pts) else np.empty((0, 4), dtype=float)
        ref_set = self._pareto_nondominated(final_pts) if final_pts.size else final_pts
        ref_set_norm = self._normalize_points(ref_set, obj_min, obj_range, ref) if ref_set.size else ref_set

        # 5) Compute indicators per generation
        self.convergence_data = {}
        for alg_name, rec in run_records.items():
            history = rec["history"]
            hv_series, igd_series, spread_series, nns_series, gen_series = [], [], [], [], []

            for gen_idx, front in enumerate(history):
                pts = []
                if front:
                    for sol in front:
                        if getattr(sol, "constraint_violation", 0.0) == 0:
                            pts.append(sol.objectives)

                if len(pts) == 0:
                    hv, igd, spr, nns = 0.0, float("nan"), float("nan"), float("nan")
                else:
                    pts = np.asarray(pts, dtype=float)
                    pts_norm = self._normalize_points(pts, obj_min, obj_range, ref)
                    pts_norm = np.unique(pts_norm, axis=0)
                    hv = self._hv_mc_normalized(pts_norm, samples)
                    igd = self._igd(pts_norm, ref_set_norm)
                    spr = self._spread_delta(pts_norm, ref_set_norm)
                    nns = self._nns(pts_norm)

                gen_series.append(gen_idx)
                hv_series.append(hv)
                igd_series.append(igd)
                spread_series.append(spr)
                nns_series.append(nns)

            self.convergence_data[alg_name] = {
                "generations": gen_series,
                "hypervolume": hv_series,
                "igd": igd_series,
                "spread": spread_series,
                "nns": nns_series,
                "runtime": rec["runtime"],
            }

        # Figures
        self._plot_metric_figure(metric_key="hypervolume",
                                 ylabel="Hypervolume (Normalized)",
                                #  title="(a) Convergence Behavior on Large-Scale Instance L-07",
                                 filename="figure1a_convergence.png",
                                 higher_is_better=True)

        self._plot_metric_figure(metric_key="igd",
                                 ylabel="IGD (lower is better)",
                                #  title="(b) IGD over Generations (Large-Scale Instance L-07)",
                                 filename="figure1b_igd.png",
                                 higher_is_better=False)

        self._plot_metric_figure(metric_key="spread",
                                 ylabel="Spread Delta (lower is better)",
                                #  title="(c) Spread over Generations (Large-Scale Instance L-07)",
                                 filename="figure1c_spread.png",
                                 higher_is_better=False)

        self._plot_metric_figure(metric_key="nns",
                                 ylabel="NNS (lower is better)",
                                #  title="(d)Nearest-Neighbor Spacing over Generations (Large-Scale Instance L-07)",
                                 filename="figure1d_nns.png",
                                 higher_is_better=False)

        # Save summary CSV for the medium instance
        self.generate_quality_metrics_table()

    def _plot_metric_figure(self, metric_key: str, ylabel: str, filename: str, higher_is_better: bool):
        plt.figure(figsize=(10, 6))

        styles = {
            Algorithm.E_NSGA_II: {"linestyle": "-", "linewidth": 2, "label": "E-NSGA-II"},
            Algorithm.NSGA_II: {"linestyle": "--", "linewidth": 2, "label": "NSGA-II"},
            Algorithm.MOPSO: {"linestyle": ":", "linewidth": 2, "label": "MOPSO"},
        }

        for alg_name, data in self.convergence_data.items():
            xs = data.get("generations", [])
            ys = np.asarray(data.get(metric_key, []), dtype=float)

            if len(xs) == 0 or ys.size == 0:
                continue

            # mask NaNs for metrics like IGD/Spread/NNS (when no feasible solutions)
            mask = ~np.isnan(ys)
            if not mask.any():
                continue

            xs_plot = np.asarray(xs, dtype=int)[mask]
            ys_plot = ys[mask]

            plt.plot(xs_plot, ys_plot, **styles[alg_name])

        plt.xlabel("Generation", fontsize=12, fontweight="bold")
        plt.ylabel(ylabel, fontsize=12, fontweight="bold")
        # plt.title(title, fontsize=14, fontweight="bold", pad=20)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        plt.tight_layout()

        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"\nSaved '{filename}'")
        plt.show()

    def generate_quality_metrics_table(self):
        """Save final HV/IGD/Spread/NNS of the convergence experiment into CSV."""
        if not self.convergence_data:
            return

        rows = []
        for alg, data in self.convergence_data.items():
            def last_valid(arr):
                arr = np.asarray(arr, dtype=float)
                arr = arr[~np.isnan(arr)]
                return float(arr[-1]) if arr.size else float("nan")

            rows.append({
                "Algorithm": alg.value,
                "Final HV (norm)": last_valid(data.get("hypervolume", [])),
                "Final IGD": last_valid(data.get("igd", [])),
                "Final Spread": last_valid(data.get("spread", [])),
                "Final NNS": last_valid(data.get("nns", [])),
                "Runtime (s)": float(data.get("runtime", float("nan"))),
            })

        df = pd.DataFrame(rows)
        df.to_csv("quality_metrics_summary.csv", index=False)
        print("\nSaved 'quality_metrics_summary.csv'")
    def plot_scaling_from_file(self, filename="scaling_data.json"):
        """Load data from file and replot Figure 2 without running experiments"""
        import json
        import os
        
        if not os.path.exists(filename):
            print(f"Error: File {filename} not found. Please run experiment first.")
            return

        print(f"Loading data from {filename}...")
        with open(filename, "r") as f:
            raw_data = json.load(f)
        self.scaling_data=raw_data
        # Translated English comment
        self.runtime_data = {}
        for scale, alg_dict in raw_data.items():
            self.runtime_data[scale] = {}
            for alg_str, data in alg_dict.items():
                # Translated English comment
                # Translated English comment
                found_alg = None
                for alg in Algorithm:
                    if alg.value == alg_str:
                        found_alg = alg
                        break
                
                if found_alg:
                    self.runtime_data[scale][found_alg] = data
        
        print("Data loaded. Generating figure...")
        self._plot_scaling_figure()
    # ============================
    # NEW: Case Study Visualization Experiment
    # ============================

    @staticmethod
    def _extract_uav_routes_full(uav_sequence: List[int]) -> List[List[int]]:
        """Split full UAV sequence into routes (keep restaurants + rendezvous), without depot 0."""
        routes: List[List[int]] = []
        cur: List[int] = []
        for nid in uav_sequence:
            if nid == 0:
                if cur:
                    routes.append(cur)
                    cur = []
            else:
                cur.append(nid)
        if cur:
            routes.append(cur)
        return routes

    @staticmethod
    def _get_rider_start_node(instance: Instance, rider_assignment: Dict[int, int], rider_id: int) -> int:
        """Consistent with decode(): first rendezvous assigned to rider_id; fallback to depot."""
        for t, rid in rider_assignment.items():
            if rid == rider_id:
                return int(t)
        return 0

    @staticmethod
    def _select_representative_solution(front: List[Chromosome]) -> Optional[Chromosome]:
        """Pick a 'knee-like' representative solution (closest to ideal point in normalized space)."""
        feas = [s for s in front if getattr(s, "constraint_violation", 0.0) == 0]
        if not feas:
            return None
        objs = np.asarray([s.objectives for s in feas], dtype=float)
        ideal = np.min(objs, axis=0)
        nadir = np.max(objs, axis=0)
        rng = nadir - ideal
        rng[rng < 1e-12] = 1.0
        norm = (objs - ideal) / rng
        d = np.linalg.norm(norm, axis=1)
        return feas[int(np.argmin(d))]
    def _plot_nodes(self, ax, instance: Instance, show_labels: bool = True, route_view: str = "all"):
        """
        route_view: 'all' (show all), 'uav' (fade customers), 'rider' (fade restaurants and depot)
        """
        nodes = instance.nodes
        depot = [n for n in nodes.values() if n.node_type == "depot"]
        restaurants = [n for n in nodes.values() if n.node_type == "restaurant"]
        customers = [n for n in nodes.values() if n.node_type == "customer"]
        rendezvous = [n for n in nodes.values() if n.node_type == "rendezvous"]
        rendezvous_display: Dict[int, Tuple[float, float]] = {}

        # Keep anti-overlap logic for rendezvous close to depot.
        if depot:
            d0 = depot[0]
            near_threshold_sq = 0.16 ** 2
            offset_mag = 0.10
            n_rdv = max(1, len(rendezvous))
            for idx, n in enumerate(rendezvous):
                dx = n.x - d0.x
                dy = n.y - d0.y
                dist_sq = dx * dx + dy * dy
                if dist_sq < near_threshold_sq:
                    base_angle = np.arctan2(dy, dx) if dist_sq > 1e-10 else (2.0 * np.pi * idx / n_rdv)
                    angle = base_angle + 0.60
                    rendezvous_display[n.node_id] = (
                        n.x + offset_mag * float(np.cos(angle)),
                        n.y + offset_mag * float(np.sin(angle)),
                    )
                else:
                    rendezvous_display[n.node_id] = (n.x, n.y)
        else:
            for n in rendezvous:
                rendezvous_display[n.node_id] = (n.x, n.y)

        # Keep label offset logic.
        label_offsets = [
            (0.085, 0.070), (0.090, -0.075), (-0.095, 0.075), (-0.095, -0.075),
            (0.110, 0.000), (-0.110, 0.000), (0.000, 0.095), (0.000, -0.095),
        ]
        placed_labels: List[Tuple[float, float]] = []

        def place_label(
            x: float,
            y: float,
            text: str,
            color: str,
            fontsize: int = 9,
            bold: bool = True,
            offset_shift: int = 0,
            alpha: float = 1.0,
        ):
            min_sep_sq = 0.026
            for step in range(len(label_offsets)):
                dx, dy = label_offsets[(step + offset_shift) % len(label_offsets)]
                tx, ty = x + dx, y + dy
                if all((tx - px) ** 2 + (ty - py) ** 2 >= min_sep_sq for px, py in placed_labels):
                    ha = "left" if dx > 1e-9 else ("right" if dx < -1e-9 else "center")
                    va = "bottom" if dy > 1e-9 else ("top" if dy < -1e-9 else "center")
                    txt = ax.text(
                        tx,
                        ty,
                        text,
                        fontsize=fontsize,
                        fontweight="bold" if bold else "normal",
                        color=color,
                        ha=ha,
                        va=va,
                        alpha=alpha,
                    )
                    txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=alpha)])
                    placed_labels.append((tx, ty))
                    return
            dx, dy = label_offsets[offset_shift % len(label_offsets)]
            tx, ty = x + dx, y + dy
            ha = "left" if dx > 1e-9 else ("right" if dx < -1e-9 else "center")
            va = "bottom" if dy > 1e-9 else ("top" if dy < -1e-9 else "center")
            txt = ax.text(
                tx,
                ty,
                text,
                fontsize=fontsize,
                fontweight="bold" if bold else "normal",
                color=color,
                ha=ha,
                va=va,
                alpha=alpha,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=alpha)])
            placed_labels.append((tx, ty))

        # Dynamic alpha (focus view) + academic palette.
        alpha_depot = 0.15 if route_view == "rider" else 1.0
        alpha_rest = 0.15 if route_view == "rider" else 0.95
        alpha_cust = 0.15 if route_view == "uav" else 0.85
        alpha_rdv = 1.0  # Rendezvous is always the key anchor.

        if depot:
            ax.scatter(
                [depot[0].x],
                [depot[0].y],
                marker="*",
                s=350,
                color="#B22222",
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
                alpha=alpha_depot,
                label="Depot",
            )
            if show_labels and alpha_depot > 0.5:
                place_label(depot[0].x, depot[0].y, "D0", "#8B0000", fontsize=10, offset_shift=7)

        if restaurants:
            ax.scatter(
                [n.x for n in restaurants],
                [n.y for n in restaurants],
                marker="s",
                s=80,
                color="#D55E00",
                edgecolors="black",
                linewidths=0.6,
                zorder=4,
                alpha=alpha_rest,
                label="Restaurant",
            )
            if show_labels and alpha_rest > 0.5:
                for idx, n in enumerate(restaurants):
                    place_label(n.x, n.y, f"R{n.node_id}", "#8B4500", fontsize=8, offset_shift=idx)

        if rendezvous:
            rdv_x = [rendezvous_display[n.node_id][0] for n in rendezvous]
            rdv_y = [rendezvous_display[n.node_id][1] for n in rendezvous]
            ax.scatter(
                rdv_x,
                rdv_y,
                marker="^",
                s=120,
                color="#009E73",
                edgecolors="black",
                linewidths=0.8,
                zorder=6,
                alpha=alpha_rdv,
                label="Rendezvous",
            )
            if show_labels:
                for idx, n in enumerate(rendezvous):
                    x_disp, y_disp = rendezvous_display[n.node_id]
                    place_label(x_disp, y_disp, f"T{n.node_id}", "#006400", fontsize=9, offset_shift=idx + 2)

        if customers:
            ax.scatter(
                [n.x for n in customers],
                [n.y for n in customers],
                marker="o",
                s=40,
                color="#56B4E9",
                edgecolors="#444444",
                linewidths=0.4,
                alpha=alpha_cust,
                zorder=2,
                label="Customer",
            )

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#DDDDDD")

    def _plot_route_with_arrows(
        self,
        ax,
        xs: List[float],
        ys: List[float],
        color: str,
        linewidth: float = 1.5,
        alpha: float = 0.85,
        linestyle: str = "-",
        arrow_alpha: float = 0.9,
        arrow_scale: float = 6.0,
        min_arrow_dist_sq: float = 0.05,
    ):
        """Plot route lines and sparse direction arrows for publication-style clarity."""
        ax.plot(xs, ys, linewidth=linewidth, color=color, alpha=alpha, linestyle=linestyle, zorder=1)
        for i in range(len(xs) - 1):
            x1, y1 = xs[i], ys[i]
            x2, y2 = xs[i + 1], ys[i + 1]
            dist_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
            if dist_sq < min_arrow_dist_sq:
                continue
            arr = FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle="-|>",
                mutation_scale=arrow_scale,
                color=color,
                linewidth=0,
                alpha=arrow_alpha,
                zorder=2,
            )
            ax.add_patch(arr)

    def _plot_instance_and_routes(self, instance: Instance, sol: Chromosome, filename: str = "case1_layout_routes.png"):
        nodes = instance.nodes
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Academic route colors with lower saturation than defaults.
        uav_colors = ["#0072B2", "#D55E00", "#CC79A7", "#009E73", "#F0E442"]
        rider_colors = ["#8C564B", "#9467BD", "#E377C2", "#7F7F7F", "#17BECF"]
        route_styles = ["-", "--", "-.", ":"]

        # (a) Layout
        axes[0].set_title("(a) Instance Topology", fontsize=14, fontweight="bold", pad=12)
        self._plot_nodes(axes[0], instance, show_labels=True, route_view="all")

        # (b) UAV routes (fade customer nodes)
        axes[1].set_title("(b) UAV Flight Trajectories", fontsize=14, fontweight="bold", pad=12)
        self._plot_nodes(axes[1], instance, show_labels=False, route_view="uav")
        uav_routes = self._extract_uav_routes_full(sol.uav_sequence)
        uav_handles = []
        n_uav = max(len(uav_routes), 1)

        for k, route in enumerate(uav_routes):
            path = [0] + route + [0]
            xs = [nodes[i].x for i in path]
            ys = [nodes[i].y for i in path]
            color = uav_colors[k % len(uav_colors)]

            if len(xs) >= 2:
                theta = 2 * np.pi * k / n_uav
                spread = 0.05
                dx, dy = spread * np.cos(theta), spread * np.sin(theta)
                xs[0], ys[0] = xs[0] + dx, ys[0] + dy
                xs[-1], ys[-1] = xs[-1] + dx, ys[-1] + dy

            self._plot_route_with_arrows(
                axes[1],
                xs,
                ys,
                color=color,
                linewidth=1.2,
                alpha=0.9,
                linestyle=route_styles[k % len(route_styles)],
                arrow_alpha=0.8,
                arrow_scale=5.0,
                min_arrow_dist_sq=0.03,
            )
            uav_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linewidth=1.5,
                    linestyle=route_styles[k % len(route_styles)],
                    label=f"UAV {k+1}",
                )
            )

        # (c) Rider routes (fade depot and restaurants)
        axes[2].set_title("(c) Rider Delivery Paths", fontsize=14, fontweight="bold", pad=12)
        self._plot_nodes(axes[2], instance, show_labels=False, route_view="rider")

        rider_to_customers: Dict[int, List[int]] = {}
        for rid, rroute in sol.rider_routes:
            if not rroute:
                continue
            rider_to_customers.setdefault(rid, []).extend(rroute)

        rider_handles = []
        for k_idx, (rid, cust_list) in enumerate(rider_to_customers.items()):
            start = self._get_rider_start_node(instance, sol.rider_assignment, rid)
            path = [start] + cust_list
            xs = [nodes[i].x for i in path]
            ys = [nodes[i].y for i in path]
            color = rider_colors[k_idx % len(rider_colors)]

            self._plot_route_with_arrows(
                axes[2],
                xs,
                ys,
                color=color,
                linewidth=1.2,
                alpha=0.9,
                linestyle="-",
                arrow_alpha=0.85,
                arrow_scale=6.0,
                min_arrow_dist_sq=0.02,
            )
            rider_handles.append(Line2D([0], [0], color=color, linewidth=1.5, label=f"Rider {rid}"))

        # Compact bottom global legend
        node_handles = [
            Line2D([0], [0], marker="*", linestyle="None", markerfacecolor="#B22222", markeredgecolor="black", markersize=14, label="Depot"),
            Line2D([0], [0], marker="s", linestyle="None", markerfacecolor="#D55E00", markeredgecolor="black", markersize=10, label="Restaurant"),
            Line2D([0], [0], marker="^", linestyle="None", markerfacecolor="#009E73", markeredgecolor="black", markersize=11, label="Rendezvous"),
            Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="#56B4E9", markeredgecolor="#444444", markersize=8, label="Customer"),
        ]

        unique_handles = list(dict.fromkeys(node_handles + uav_handles + rider_handles))
        if unique_handles:
            fig.legend(
                handles=unique_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.05),
                ncol=min(8, len(unique_handles)),
                frameon=False,
                fontsize=11,
                columnspacing=1.5,
            )

        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(filename, dpi=400, bbox_inches="tight")
        print(f"\nSaved '{filename}'")
        plt.close(fig)

    def _plot_assignment_graph(
        self,
        instance: Instance,
        sol: Chromosome,
        filename: str = "case2_assignment_graph.png",
        title: str = "Assignment Relationships (Restaurant -> Rendezvous -> Rider -> Customer)",
    ):
        """Four-column assignment graph for case-2 with rider filtering and publication-friendly styling."""

        nodes = instance.nodes
        preferred_riders = [0, 1]

        rider_pool = sorted(set([rid for _, rid in sol.rider_assignment.items()] + [rid for rid, _ in sol.rider_routes]))
        riders = [rid for rid in preferred_riders if rid in rider_pool]
        if not riders:
            riders = rider_pool[:2]

        rider_to_customers: Dict[int, List[int]] = {}
        for rid, route in sol.rider_routes:
            if rid not in riders:
                continue
            rider_to_customers.setdefault(rid, [])
            rider_to_customers[rid].extend(route)
        for rid in riders:
            rider_to_customers.setdefault(rid, [])

        rider_assignment_filtered = {t: k for t, k in sol.rider_assignment.items() if k in riders}
        rendezvous = sorted(rider_assignment_filtered.keys())
        restaurants = sorted([r for r, t in sol.transfer_mapping.items() if t in rendezvous])
        customers = sorted(set([c for rid in riders for c in rider_to_customers.get(rid, [])]))

        if not rendezvous:
            rendezvous = sorted([n.node_id for n in nodes.values() if n.node_type == "rendezvous"])
        if not restaurants:
            restaurants = sorted([n.node_id for n in nodes.values() if n.node_type == "restaurant"])
        if not customers:
            all_customers = []
            for _, route in sol.rider_routes:
                all_customers.extend(route)
            customers = sorted(set(all_customers))

        xR, xT, xK, xC = 0.0, 2.2, 4.4, 6.8

        def y_positions(n: int):
            if n <= 1:
                return [0.5]
            return list(np.linspace(0.08, 0.92, n))

        y_rest = dict(zip(restaurants, y_positions(len(restaurants))))
        y_rdv = dict(zip(rendezvous, y_positions(len(rendezvous))))
        y_rider = dict(zip(riders, y_positions(len(riders))))
        y_cust = dict(zip(customers, y_positions(len(customers))))

        rider_colors = {0: "#1f77b4", 1: "#ff7f0e"}
        fallback_rider_colors = ["#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        for idx, rid in enumerate(riders):
            if rid not in rider_colors:
                rider_colors[rid] = fallback_rider_colors[idx % len(fallback_rider_colors)]

        restaurant_cmap = plt.cm.get_cmap("tab20", max(1, len(restaurants)))
        customer_cmap = plt.cm.get_cmap("tab20", max(1, len(customers)))
        restaurant_colors = {r: restaurant_cmap(i) for i, r in enumerate(restaurants)}
        customer_colors = {c: customer_cmap(i) for i, c in enumerate(customers)}

        fig, ax = plt.subplots(figsize=(14, 7))
        # ax.set_title(title, fontsize=16, fontweight="bold", pad=16)
        ax.set_facecolor("white")

        for r in restaurants:
            color = restaurant_colors.get(r, "#7f7f7f")
            ax.scatter([xR], [y_rest[r]], marker="s", s=160, color=color, edgecolors="black", linewidths=0.4, zorder=5)
            ax.text(xR - 0.1, y_rest[r], f"R{r}", ha="right", va="center", fontsize=10)

        for t in rendezvous:
            assigned_rider = rider_assignment_filtered.get(t, None)
            color = rider_colors.get(assigned_rider, "#7f7f7f")
            ax.scatter([xT], [y_rdv[t]], marker="^", s=190, color=color, edgecolors="black", linewidths=0.4, zorder=5)
            ax.text(xT, y_rdv[t] + 0.03, f"T{t}", ha="center", va="bottom", fontsize=10)

        for k in riders:
            color = rider_colors.get(k, "#7f7f7f")
            cnt = len(rider_to_customers.get(k, []))
            ax.scatter([xK], [y_rider[k]], marker="o", s=220, color=color, edgecolors="black", linewidths=0.4, zorder=6)
            ax.text(xK, y_rider[k] + 0.03, f"Rider {k}\n({cnt} cust)", ha="center", va="bottom", fontsize=10)

        for c in customers:
            color = customer_colors.get(c, "#7f7f7f")
            ax.scatter([xC], [y_cust[c]], marker="o", s=75, color=color, edgecolors="black", linewidths=0.2, zorder=5)
            ax.text(xC + 0.08, y_cust[c], f"C{c}", ha="left", va="center", fontsize=9)

        for r, t in sol.transfer_mapping.items():
            if r in y_rest and t in y_rdv:
                color = restaurant_colors.get(r, "#9a9a9a")
                ax.plot([xR, xT], [y_rest[r], y_rdv[t]], color=color, alpha=0.50, linewidth=1.5, zorder=2)

        for t, k in rider_assignment_filtered.items():
            if t in y_rdv and k in y_rider:
                color = rider_colors.get(k, "#9a9a9a")
                ax.plot([xT, xK], [y_rdv[t], y_rider[k]], color=color, alpha=0.55, linewidth=1.6, linestyle="--", zorder=2)

        for k, custs in rider_to_customers.items():
            if k not in y_rider:
                continue
            for c in custs:
                if c in y_cust:
                    color = customer_colors.get(c, "#b0b0b0")
                    ax.plot([xK, xC], [y_rider[k], y_cust[c]], color=color, alpha=0.35, linewidth=1.0, zorder=1)

        ax.set_xlim(-0.9, 8.1)
        ax.set_ylim(0.0, 1.12)
        ax.axis("off")

        header_y = 1.04
        ax.text(xR, header_y, "Restaurants", ha="center", va="bottom", fontsize=13, fontweight="bold")
        ax.text(xT, header_y, "Rendezvous", ha="center", va="bottom", fontsize=13, fontweight="bold")
        ax.text(xK, header_y, "Riders", ha="center", va="bottom", fontsize=13, fontweight="bold")
        ax.text(xC, header_y, "Customers", ha="center", va="bottom", fontsize=13, fontweight="bold")

        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        plt.savefig(filename, dpi=400, bbox_inches="tight")
        print(f"\nSaved '{filename}'")
        plt.show()

    def plot_case_from_file(self, filename: str = "case_full_data.json"):
        """
        Rebuild and redraw all case-study figures (case 1, 2, 3, 4 and 2D rank-0)
        from a saved JSON file, without re-running optimization.

        """
        import os
        import json

        if not os.path.exists(filename):
            print(f"Error: {filename} not found. Please run the case experiment without --plot_only first.")
            return

        print(f"Loading full case data from {filename}...")
        with open(filename, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Translated English comment
        class MockSol:
            def __init__(self, objectives):
                self.objectives = objectives
                self.constraint_violation = 0.0

        # Translated English comment
        pareto_objectives = raw_data.get("pareto_objectives", [])
        if not pareto_objectives:
            print(f"Error: '{filename}' has no 'pareto_objectives'.")
            return
        pareto_data = [MockSol([float(v) for v in obj[:4]]) for obj in pareto_objectives]

        # Translated English comment
        rep_data = raw_data.get("representative")
        representative = None
        if rep_data:
            representative = MockSol([float(v) for v in rep_data.get("objectives", [0.0, 0.0, 0.0, 0.0])[:4]])
            representative.uav_sequence = [int(x) for x in rep_data.get("uav_sequence", [])]
            representative.transfer_mapping = {
                int(k): int(v) for k, v in rep_data.get("transfer_mapping", {}).items()
            }
            representative.rider_assignment = {
                int(k): int(v) for k, v in rep_data.get("rider_assignment", {}).items()
            }
            representative.rider_routes = [
                (int(rid), [int(n) for n in list(route)])
                for rid, route in rep_data.get("rider_routes", [])
            ]

        rep_cnt = 1 if representative else 0
        print(f"Reconstructed {len(pareto_data)} Pareto points and {rep_cnt} Representative Solution.")

        # Translated English comment
        instance_meta = raw_data.get("instance_meta", {})
        base_seed = int(instance_meta.get("base_seed", 42))
        scale = str(instance_meta.get("scale", "medium"))
        instance_id = int(instance_meta.get("instance_id", 1))

        random.seed(base_seed)
        np.random.seed(base_seed)
        generator = InstanceGenerator()
        instance = generator.generate_instance(scale, instance_id)

        print("[Plotting] Generating Charts from Saved Data...")
        if representative:
            self._plot_instance_and_routes(instance, representative, filename="case1_layout_routes.png")
            self._plot_assignment_graph(instance, representative, filename="case2_assignment_graph.png")

        self._plot_parallel_coordinates(pareto_data, highlight=representative, filename="case4_parallel_coords.png")
        self._plot_pareto_front_3d_color(
            surface_data=pareto_data,
            scatter_data=pareto_data,
            highlight=representative,
            filename="case3_pareto3d_color.png",
            # title="3Case Study:Pareto(3D)-color=emissions",
        )
        self._plot_rank0_cost_makespan_2d(pareto_data, filename="case_rank0_cost_makespan_2d.png")
        print("[Finished] All visual outputs have been regenerated from local storage.")

    def _save_full_case_data(
        self,
        pareto_data: List[Chromosome],
        highlight: Optional[Chromosome],
        filename: str = "case_full_data.json",
    ):
        """
        Save complete case-study data:
        1) rank-0 objective vectors
        2) representative solution encoding for plot-only mode

        """
        import json

        data = {
            "pareto_objectives": [
                [float(v) for v in list(s.objectives[:4])]
                for s in pareto_data
            ],
            "representative": None,
        }

        # Translated English comment
        instance_meta = getattr(self, "_case_instance_meta", None)
        if isinstance(instance_meta, dict):
            data["instance_meta"] = {
                "base_seed": int(instance_meta.get("base_seed", 42)),
                "scale": str(instance_meta.get("scale", "medium")),
                "instance_id": int(instance_meta.get("instance_id", 1)),
            }

        if highlight:
            data["representative"] = {
                "objectives": [float(v) for v in list(highlight.objectives[:4])],
                "uav_sequence": [int(x) for x in list(getattr(highlight, "uav_sequence", []))],
                # Translated English comment
                "transfer_mapping": {
                    str(int(k)): int(v) for k, v in dict(getattr(highlight, "transfer_mapping", {})).items()
                },
                "rider_assignment": {
                    str(int(k)): int(v) for k, v in dict(getattr(highlight, "rider_assignment", {})).items()
                },
                "rider_routes": [
                    [int(rid), [int(n) for n in list(route)]]
                    for rid, route in list(getattr(highlight, "rider_routes", []))
                ],
            }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[System] Full case data accurately saved to '{filename}'")

    def _save_3d_pareto_params(self, surface_data, scatter_data, highlight, filename):
        """
        Save 3D Pareto plotting parameters to JSON.

        """
        import json
        def extract(sols):
            return [list(s.objectives[:4]) for s in sols]

        data = {
            "surface_data": extract(surface_data),
            "scatter_data": extract(scatter_data),
            "highlight": list(highlight.objectives[:4]) if highlight else None
        }

        with open(filename, "w") as f:
            json.dump(data, f)
        print(f"[System] 3D parameters saved to '{filename}'")

    def _plot_pareto_front_3d_color(
        self,
        surface_data: List[Chromosome],    
        scatter_data: List[Chromosome],    
        highlight: Optional[Chromosome] = None,
        filename: str = "case3_pareto3d_color.png",
        title: str = "Case Study:Pareto(3D)-color=emissions",
        fit_surface: bool = True,
        surface_grid: int = 60,            # 恢复到 60，保证平滑度
        surface_alpha: float = 0.3,        # <--- 回归旧代码的核心：高透明度
    ):
        """
        Ultimate Hybrid Version:
        - Logic: New (Smooth shape, visible star, clean background).
        - Rendering: Old (High transparency alpha=0.3, edgecolor='none') -> No Grid!
        """
        try:
            from scipy.interpolate import Rbf
            from matplotlib import cm
            from matplotlib.colors import Normalize
            import matplotlib.patches as mpatches
            import random
        except ImportError:
            return

        # --- 1. 数据准备 ---
        s_sols = [s for s in surface_data if getattr(s, "constraint_violation", 0.0) == 0]
        if len(s_sols) < 10: return
        s_objs = np.asarray([s.objectives[:4] for s in s_sols], dtype=float)
        sx, sy, sz = s_objs[:, 0], s_objs[:, 1], s_objs[:, 3] 

        p_sols = [s for s in scatter_data if getattr(s, "constraint_violation", 0.0) == 0]
        if not p_sols: p_sols = s_sols
        p_objs = np.asarray([s.objectives[:4] for s in p_sols], dtype=float)
        px, py, pemi, ppen = p_objs[:, 0], p_objs[:, 1], p_objs[:, 2], p_objs[:, 3]

        fig = plt.figure(figsize=(12, 10), dpi=300)
        ax = fig.add_subplot(111, projection='3d')

        # --- 2. 绘制曲面 (使用旧代码的材质参数) ---
        if fit_surface:
            # 归一化 + 插值 (保持新代码的平滑算法)
            x_min, x_max = sx.min(), sx.max()
            y_min, y_max = sy.min(), sy.max()
            x_range = max(x_max - x_min, 1e-6)
            y_range = max(y_max - y_min, 1e-6)
            
            x_n = (sx - x_min) / x_range
            y_n = (sy - y_min) / y_range
            
            xi_n = np.linspace(0, 1, surface_grid)
            yi_n = np.linspace(0, 1, surface_grid)
            XI_N, YI_N = np.meshgrid(xi_n, yi_n)
            
            try:
               
                rbf = Rbf(x_n, y_n, sz, function='multiquadric', smooth=0.22)
                ZI = rbf(XI_N, YI_N)
                
                # 还原坐标
                XI = XI_N * x_range + x_min
                YI = YI_N * y_range + y_min
                ZI = np.maximum(ZI, 0)
                z_limit = sz.max() * 1.2
                ZI = np.minimum(ZI, z_limit)

                # === 关键复刻：旧代码的渲染参数 ===
                ax.plot_surface(
                    XI, YI, ZI,
                    color='#dddddd',       # 旧代码的浅灰色
                    alpha=surface_alpha,   # 0.3 (高透明)
                    edgecolor='none',      # 绝对不画边框
                    antialiased=True,      # 开启抗锯齿
                    shade=True,            # 保留光影
                    rstride=1, cstride=1,  # 网格最密
                    zorder=1
                )
            except Exception as e:
                print(f"Surface error: {e}")

        # --- 3. 绘制背景点 (保持新代码的克制) ---
        if len(s_objs) > 200:
            bg_indices = random.sample(range(len(s_objs)), 200)
            bg_pts = s_objs[bg_indices]
        else:
            bg_pts = s_objs
            
        ax.scatter(
            bg_pts[:, 0], bg_pts[:, 1], bg_pts[:, 3],
            c='gray', 
            s=8,          
            alpha=0.2,    # 稍微调低一点透明度配合曲面
            marker='.',
            depthshade=False,
            zorder=2,
            label='Explored'
        )

        # --- 4. 绘制前景点 (保持新代码的清晰) ---
        norm_c = Normalize(vmin=pemi.min(), vmax=pemi.max())
        cmap_pts = cm.get_cmap('viridis') 
        
        sc = ax.scatter(
            px, py, ppen,
            c=pemi,            
            cmap=cmap_pts,
            norm=norm_c,
            s=70,              
            edgecolors='k',    
            linewidth=0.6,
            alpha=1.0,         
            zorder=50,         
            label='Pareto Front'
        )

        # --- 5. Highlight Selected (保持新代码的可见性) ---
        if highlight is not None:
            h = np.asarray(highlight.objectives[:4], dtype=float)
            # 白底 + 红芯
            ax.scatter([h[0]], [h[1]], [h[3]], s=400, marker='*', c='white', alpha=1.0, zorder=99)
            ax.scatter([h[0]], [h[1]], [h[3]], s=250, marker='*', c='red', 
                       edgecolors='k', linewidth=0.5, zorder=100, label='Selected')
            # 投影线
            ax.plot([h[0]], [h[1]], [h[3]], 
                    color='red', linestyle='--', linewidth=1.5, alpha=0.8, zorder=100)

        # --- 6. 装饰 ---
        ax.set_xlabel('\nTotal Cost', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_ylabel('\nMakespan (min)', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_zlabel('\nService Penalty(lower is better)', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_zlim(bottom=0)
        ax.view_init(elev=25, azim=130)

        cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Carbon Emissions (kg CO2,4th obj)', fontsize=11, fontweight='bold')

        surf_proxy = mpatches.Patch(color='#dddddd', alpha=0.5, label='Pareto Surface')
        handles, labels = ax.get_legend_handles_labels()
        final_handles = [surf_proxy]
        for h, l in zip(handles, labels):
            if l in ['Pareto Front', 'Selected']:
                final_handles.append(h)
        
        ax.legend(handles=final_handles, loc='upper left', fontsize=9, framealpha=0.8)

        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.grid(True, linestyle='--', alpha=0.25)

        plt.title(title, fontsize=14, fontweight='bold', y=1.02, pad=10)
        plt.tight_layout()
        plt.savefig(filename, bbox_inches='tight')
        plt.show()

    def _plot_rank0_cost_makespan_2d(
        self,
        pareto_data: List[Chromosome],
        filename: str = "case_rank0_cost_makespan_2d.png",
        title: str = "Rank-0 distribution on (Cost, Makespan)",
        bins: int = 15,
    ):
        import numpy as np
        import matplotlib.pyplot as plt

        if not pareto_data:
            print("[Warn] Empty pareto_data, skip 2D plot.")
            return

        F = np.array([s.objectives[:4] for s in pareto_data], dtype=float)
        x, y = F[:, 0], F[:, 1]

        # Translated English comment
        x_span = np.ptp(x) + 1e-12
        y_span = np.ptp(y) + 1e-12
        xi = np.clip(((x - x.min()) / x_span * bins).astype(int), 0, bins - 1)
        yi = np.clip(((y - y.min()) / y_span * bins).astype(int), 0, bins - 1)
        occ = len(set(zip(xi, yi)))
        occ_ratio = occ / (bins * bins)

        plt.figure(figsize=(7.5, 6), dpi=250)
        plt.scatter(x, y, s=35, edgecolors="k", linewidths=0.4, alpha=0.9)

        plt.xlabel("Total Operational Cost")
        plt.ylabel("Makespan (min)")
        plt.title(f"{title}\nOccupied bins: {occ}/{bins*bins} = {occ_ratio:.1%}")

        # Translated English comment
        # Translated English comment
        x_lines = np.linspace(x.min(), x.max(), bins + 1)
        y_lines = np.linspace(y.min(), y.max(), bins + 1)
        for xv in x_lines:
            plt.axvline(xv, linestyle="--", linewidth=0.5, alpha=0.2)
        for yv in y_lines:
            plt.axhline(yv, linestyle="--", linewidth=0.5, alpha=0.2)

        plt.tight_layout()
        plt.savefig(filename, bbox_inches="tight")
        plt.show()
        print(f"[Save] 2D Rank0 plot saved to '{filename}'")
    def _plot_parallel_coordinates(
        self,
        solutions: List[Chromosome],
        highlight: Optional[Chromosome] = None,
        filename: str = "case4_parallel_coords.png",
        title: str = "Case Study: Parallel Coordinates (normalized objectives)",
        max_lines: int = 200,
    ):
        """Parallel coordinates plot for 4 objectives (normalized to [0,1]).
        To keep the plot readable, if there are too many solutions we sample up to `max_lines`.
        Line color is mapped to the 4th objective (service penalty) as well.
        """
        sols = [s for s in solutions if getattr(s, "constraint_violation", 0.0) == 0]
        if not sols:
            print("[Case] No feasible solutions for parallel coordinates.")
            return

        # downsample for readability
        if len(sols) > max_lines:
            sols = random.sample(sols, max_lines)

        pts = np.asarray([s.objectives[:4] for s in sols], dtype=float)
        col_names = ["Total Cost", "Makespan", "Emissions", "Service Penalty"]

        # normalize each objective to [0,1]
        mins = np.min(pts, axis=0)
        maxs = np.max(pts, axis=0)
        denom = np.maximum(maxs - mins, 1e-12)
        pts_n = (pts - mins) / denom

        pen_raw = pts[:, 3]
        pen_min, pen_max = float(np.min(pen_raw)), float(np.max(pen_raw))
        pen_den = max(pen_max - pen_min, 1e-12)
        pen_n = (pen_raw - pen_min) / pen_den

        x = np.arange(4)

        fig = plt.figure(figsize=(10.5, 6.2))
        ax = fig.add_subplot(111)
        ax.dist = 9
        for i in range(pts_n.shape[0]):
            ax.plot(x, pts_n[i], color=plt.cm.viridis(pen_n[i]), alpha=0.25, linewidth=1.0)

        # highlight a representative solution (optional)
        if highlight is not None and getattr(highlight, "constraint_violation", 0.0) == 0:
            h = np.asarray(highlight.objectives[:4], dtype=float)
            h_n = (h - mins) / denom
            ax.plot(x, h_n, color="black", alpha=0.95, linewidth=3.0, label="Selected solution")

        ax.set_xticks(x)
        ax.set_xticklabels(col_names, rotation=15, ha="right")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Normalized Objective Value", fontsize=11, fontweight="bold")
        # ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.grid(True, alpha=0.25)

        # colorbar for penalty
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=pen_min, vmax=pen_max))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Service Penalty (raw)", fontsize=10)

        if highlight is not None and getattr(highlight, "constraint_violation", 0.0) == 0:
            ax.legend(loc="upper right", frameon=True)

        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"Saved '{filename}'")
        plt.show()


 
    # def run_case_study_experiment(self, pop_size: int = 150, max_gen: int = 400, enable_local_search: bool = True):
    #     """
    #     Run Case Study Strategy:
    #     1. Scale: MEDIUM (to ensure physical existence of many Pareto solutions).
    #     2. Mining: GLOBAL HISTORY (to capture all Rank 0 solutions found during search).
    #     3. Plots: Standard logic for Case 1/2/4; Enhanced Data for Case 3.
    #     """
    #     print("\n" + "=" * 60)
    #     print("Running Case Study: Medium Scale + Global Historical Mining")
    #     print("=" * 60)
    #     SEED = 43
    #     random.seed(SEED)
    #     np.random.seed(SEED)
    # Translated English comment
    #     generator = InstanceGenerator()
    #     instance = generator.generate_instance("medium", 1)
    #     print(f"[Setup] Generated Medium Instance with {len(instance.nodes)} nodes.")

    # Translated English comment
    # Translated English comment
    #     algorithm = ENSGAII(instance, pop_size=pop_size, max_gen=max_gen)
    #     algorithm.enable_local_search = bool(enable_local_search)
        
    # Translated English comment
    #     algorithm.ls_prob = 0.05
    #     algorithm.ls_start_gen_ratio = 0.95 

    #     print(f"[Run] Starting E-NSGA-II (Pop={pop_size}, Gen={max_gen})...")
    #     start_time = time.time()
    #     _ = algorithm.run()
    #     runtime = time.time() - start_time
    #     print(f"[Run] Finished in {runtime:.2f}s")

    #     # =========================================================
    # Translated English comment
    #     # =========================================================
    #     print("[Analysis] Mining global Pareto front from evolutionary history...")
        
    #     raw_pool = []
        
    # Translated English comment
    #     if hasattr(algorithm, "best_front_history"):
    #         for front in algorithm.best_front_history:
    #             if front: 
    # Translated English comment
    #                 raw_pool.extend([s for s in front if getattr(s, "constraint_violation", 0) == 0])
        
    # Translated English comment
    #     if hasattr(algorithm, "archive"):
    #          raw_pool.extend([s for s in algorithm.archive if getattr(s, "constraint_violation", 0) == 0])
        
    # Translated English comment
    #     if hasattr(algorithm, "population"):
    #          raw_pool.extend([s for s in algorithm.population if getattr(s, "constraint_violation", 0) == 0])

    # Translated English comment
    #     unique_pool = []
    #     seen = set()
    #     for s in raw_pool:
    #         objs = getattr(s, "objectives", [])
    #         if len(objs) < 4: continue
    # Translated English comment
    #         key = tuple(np.round(objs[:4], 6)) 
    #         if key not in seen:
    #             seen.add(key)
    #             unique_pool.append(s)
        
    #     print(f"   -> Raw feasible solutions mined: {len(raw_pool)}")
    #     print(f"   -> Unique solutions after deduplication: {len(unique_pool)}")

    # Translated English comment
    # Translated English comment
    #     final_pareto_data = []
    #     if unique_pool:
    #         global_fronts = algorithm.non_dominated_sort(unique_pool)
    #         if global_fronts:
    #             final_pareto_data = global_fronts[0]
        
    #     print(f"   -> Final Global Pareto Solutions (Rank 0): {len(final_pareto_data)}")
        
    #     if not final_pareto_data:
    #         print("[Error] No feasible solutions found throughout the history. Check constraints.")
    #         return

    # Translated English comment
    # Translated English comment
    #     representative = self._select_representative_solution(final_pareto_data)

    #     # =========================================================
    # Translated English comment
    #     # =========================================================
        
    # Translated English comment
    # Translated English comment
    # Translated English comment
    #     json_filename = "case_3d_plot_data.json"
    #     self._save_3d_pareto_params(
    #         surface_data=final_pareto_data, 
    #         scatter_data=final_pareto_data, 
    #         highlight=representative, 
    #         filename=json_filename
    #     )

    #     print("[Plotting] Generating Charts...")

    # Translated English comment
    # Translated English comment
    #     self._plot_instance_and_routes(instance, representative, filename="case1_layout_routes.png")
        
    # Translated English comment
    #     self._plot_assignment_graph(instance, representative, filename="case2_assignment_graph.png")
        
    # Translated English comment
    #     self._plot_parallel_coordinates(final_pareto_data, highlight=representative, filename="case4_parallel_coords.png")

    # Translated English comment
    #     print("[Plotting] Drawing 3D Pareto Surface...")
    #     self.plot_case_from_file(filename=json_filename)

    # Translated English comment
    #     if representative:
    #         selected_row = {
    #             "Algorithm": "E-NSGA-II (Medium)",
    #             "Total Cost": representative.objectives[0],
    #             "Makespan": representative.objectives[1],
    #             "Emissions": representative.objectives[2],
    #             "Service Penalty": representative.objectives[3],
    #             "Global Pareto Count": len(final_pareto_data),
    #             "Runtime (s)": runtime,
    #         }
    #         pd.DataFrame([selected_row]).to_csv("case_selected_solution_summary.csv", index=False)
    #         print("[Finished] Summary saved to 'case_selected_solution_summary.csv'")
    def run_case_study_experiment(self, pop_size: int = 150, max_gen: int = 400, enable_local_search: bool = False):
            """
            Ultimate Case Study Strategy:
            1. Scale: MEDIUM (to ensure physical existence of many Pareto solutions).
            2. Execution: Run E-NSGA-II 5 independent times to maximize search space exploration.
            3. Mining: GLOBAL HISTORY across ALL 5 runs to capture the absolute true Rank 0 solutions.
            4. Plots: Standard logic for Case 1/2/4; Enhanced Data for Case 3.
            """
            print("\n" + "=" * 60)
            print("Running Case Study: Medium Scale + Multi-Run Global Historical Mining")
            print("=" * 60)
            
            # Translated English comment
            BASE_SEED = 42  
            random.seed(BASE_SEED)
            np.random.seed(BASE_SEED)
            
            generator = InstanceGenerator()
            instance = generator.generate_instance("medium", 1)
            self._case_instance_meta = {"base_seed": BASE_SEED, "scale": "medium", "instance_id": 1}
            print(f"[Setup] Generated Medium Instance with {len(instance.nodes)} nodes.")

            raw_pool = []
            n_runs = 5
            total_runtime = 0.0

            print(f"[Run] Starting E-NSGA-II for {n_runs} independent runs (Pop={pop_size}, Gen={max_gen})...")
            
            # Translated English comment
            for run_idx in range(n_runs):
                print(f"  -> Run {run_idx + 1}/{n_runs} starting...", end=" ")
                
                # Translated English comment
                run_seed = BASE_SEED + run_idx
                random.seed(run_seed)
                np.random.seed(run_seed)
                
                # Translated English comment
                algorithm = ENSGAII(instance, pop_size=pop_size, max_gen=max_gen)
                algorithm.enable_local_search = False
                algorithm.ls_prob = 0.05
                algorithm.ls_start_gen_ratio = 0.95 
                
                # Translated English comment
                start_time = time.time()
                _ = algorithm.run() 
                run_time = time.time() - start_time
                total_runtime += run_time
                print(f"Finished in {run_time:.2f}s")

                # =========================================================
                # Translated English comment
                # =========================================================
                if hasattr(algorithm, "best_front_history"):
                    for front in algorithm.best_front_history:
                        if front: 
                            raw_pool.extend([s for s in front if getattr(s, "constraint_violation", 0) == 0])
                
                if hasattr(algorithm, "archive"):
                    raw_pool.extend([s for s in algorithm.archive if getattr(s, "constraint_violation", 0) == 0])
                
                if hasattr(algorithm, "population"):
                    raw_pool.extend([s for s in algorithm.population if getattr(s, "constraint_violation", 0) == 0])

            # =========================================================
            # Translated English comment
            # =========================================================
            print("\n[Analysis] Mining global Pareto front from multi-run evolutionary history...")
            
            unique_pool = []
            seen = set()
            for s in raw_pool:
                objs = getattr(s, "objectives", [])
                if len(objs) < 4: continue
                # Translated English comment
                key = tuple(np.round(objs[:4], 6)) 
                if key not in seen:
                    seen.add(key)
                    unique_pool.append(s)
            
            print(f"   -> Raw feasible solutions mined (Total): {len(raw_pool)}")
            print(f"   -> Unique solutions after deduplication: {len(unique_pool)}")

            # Translated English comment
            final_pareto_data = []
            if unique_pool:
                global_fronts = algorithm.non_dominated_sort(unique_pool)
                if global_fronts:
                    final_pareto_data = global_fronts[0]
            
            print(f"   -> Final Global Pareto Solutions (Rank 0): {len(final_pareto_data)}")
            if not final_pareto_data:
                print("[Error] No feasible solutions found throughout the history. Check constraints.")
                return

            F = np.array([s.objectives[:4] for s in final_pareto_data], dtype=float)
            names = ["Cost", "Makespan", "Emissions", "Penalty"]

            print("\n[Diag] Rank0 objective ranges:")
            for i,n in enumerate(names):
                span = np.ptp(F[:, i])
                print(f"  {n:9s}: min={F[:,i].min():.6f}, max={F[:,i].max():.6f}, span={span:.6f}")
            if(len(final_pareto_data) >= 3):
                print("\n[Diag] Rank0 correlation (Pearson):")
                C = np.corrcoef(F.T)
                for i in range(4):
                    row = " ".join([f"{C[i,j]:6.2f}" for j in range(4)])
                    print(f"  {names[i]:9s}: {row}")

            # Translated English comment
            x, y = F[:,0], F[:,1]
            bins = 15
            xi = np.clip(((x - x.min()) / (np.ptp(x) + 1e-12) * bins).astype(int), 0, bins-1)
            yi = np.clip(((y - y.min()) / (np.ptp(y) + 1e-12) * bins).astype(int), 0, bins-1)
            occ = len(set(zip(xi, yi)))
            print(f"\n[Diag] Occupied bins in (Cost,Makespan) grid: {occ}/{bins*bins} = {occ/(bins*bins):.1%}")



            # Translated English comment
            representative = self._select_representative_solution(final_pareto_data)

            # =========================================================
            # Translated English comment
            # =========================================================
            json_filename = "case_full_data.json"

            # Translated English comment
            self._save_full_case_data(
                pareto_data=final_pareto_data,
                highlight=representative,
                filename=json_filename
            )

            # Translated English comment
            self.plot_case_from_file(filename=json_filename)

            # Translated English comment
            if representative:
                selected_row = {
                    "Algorithm": f"E-NSGA-II (Medium, {n_runs} Runs)",
                    "Total Cost": representative.objectives[0],
                    "Makespan": representative.objectives[1],
                    "Emissions": representative.objectives[2],
                    "Service Penalty": representative.objectives[3],
                    "Global Pareto Count": len(final_pareto_data),
                    "Total Runtime (s)": total_runtime,
                }
                pd.DataFrame([selected_row]).to_csv("case_selected_solution_summary.csv", index=False)
                print("[Finished] Summary saved to 'case_selected_solution_summary.csv'")
        
    def run_scaling_experiment(self):
        """
        Experiment 2 (final dynamic-threshold version):
        1. run on small/medium/large instances
        2. compute dynamic feasibility threshold per instance
        3. evaluate feasibility per run
        4. export runtime and feasibility statistics to CSV

        """
        print("\n" + "=" * 60)
        print("Running Scaling Experiment (n=5, Dynamic Feasibility Threshold)")
        print("=" * 60)
        
        # Translated English comment
        # Translated English comment
        AVG_LATENESS_PER_CUSTOMER = 1.0 
        PENALTY_FACTOR = 10.0  # Translated English comment

        # Translated English comment
        scales = ["small", "medium", "large"] 
        n_repeats = 5  # Translated English comment
        results = []  # Translated English comment
        
        # Translated English comment
        for scale in scales:
            print(f"\n>>> Current Scale: {scale.upper()}")
            
            # Translated English comment
            if scale == "small":
                pop_size, max_gen = 50, 100
            elif scale == "medium":
                pop_size, max_gen = 100, 200  # Translated English comment
            elif scale == "large":
                # Translated English comment
                # Translated English comment
                pop_size, max_gen = 120, 300 

            for i in range(n_repeats):
                print(f"  [Rep {i+1}/{n_repeats}] Generating...", end=" ")
                
                try:
                    # Translated English comment
                    # Translated English comment
                    generator = InstanceGenerator()
                    instance = generator.generate_instance(scale, i)
                    n_customers = len([n for n in instance.nodes.values() if n.node_type == "customer"])
                    
                    # Translated English comment
                    # Threshold = N * 2.0 * 10.0
                    # Translated English comment
                    # Translated English comment
                    # Translated English comment
                    dynamic_threshold = n_customers * AVG_LATENESS_PER_CUSTOMER * PENALTY_FACTOR
                    
                    print(f"Nodes: {n_customers} | Threshold: {int(dynamic_threshold)}")

                    # Translated English comment
                    for alg_name in [Algorithm.NSGA_II, Algorithm.MOPSO, Algorithm.E_NSGA_II]:
                        print(f"    -> {alg_name.value}...", end=" ")
                        
                        # Translated English comment
                        if alg_name == Algorithm.E_NSGA_II:
                            algorithm = ENSGAII(instance, pop_size, max_gen)
                            # Translated English comment
                            algorithm.enable_local_search = True
                            algorithm.ls_prob = 0.05
                            algorithm.ls_start_gen_ratio = 0.95
                        elif alg_name == Algorithm.NSGA_II:
                            algorithm = NSGAII(instance, pop_size, max_gen)
                        else:
                            algorithm = MOPSO(instance, pop_size, max_gen)

                        # Translated English comment
                        start_time = time.time()
                        crashed = False
                        try:
                            algorithm.run()
                        except Exception as e:
                            print(f"[Crashed: {e}]", end=" ")
                            crashed = True
                        
                        run_time = time.time() - start_time
                        
                        # Translated English comment
                        is_feasible = False
                        min_penalty_found = float('inf')

                        if not crashed:
                            # Translated English comment
                            if alg_name in [Algorithm.NSGA_II, Algorithm.E_NSGA_II]:
                                final_solutions = algorithm.population
                            else: # MOPSO
                                final_solutions = algorithm.archive
                            
                            # Translated English comment
                            for sol in final_solutions:
                                # Translated English comment
                                if sol.objectives[3] < min_penalty_found:
                                    min_penalty_found = sol.objectives[3]

                                # Translated English comment
                                if sol.constraint_violation < 1e-6 and sol.objectives[3] < dynamic_threshold:
                                    is_feasible = True
                                    break
                        
                        # Translated English comment
                        status = "OK" if is_feasible else "Infeasible"
                        # Translated English comment
                        print(f"{run_time:.1f}s | {status} (MinPen: {int(min_penalty_found)})")

                        # Translated English comment
                        results.append({
                            "Scale": scale,
                            "Algorithm": alg_name.value,
                            "Repetition": i + 1,
                            "Customer_Count": n_customers,
                            "Threshold": int(dynamic_threshold),  # Translated English comment
                            "Runtime_s": round(run_time, 2),
                            "Feasible": 1 if is_feasible else 0
                        })
                
                except Exception as e:
                    print(f"  Instance generation error: {e}")
                    import traceback
                    traceback.print_exc()

        # Translated English comment
        print("\n" + "-" * 60)
        if results:
            df = pd.DataFrame(results)
            
            # Translated English comment
            df.to_csv("experiment2_raw.csv", index=False)
            print("1. Saved raw data to 'experiment2_raw.csv'")
            
            # Translated English comment
            summary = df.groupby(["Scale", "Algorithm"]).agg(
                Avg_Runtime=("Runtime_s", "mean"),
                Feasibility_Rate=("Feasible", "mean"),
                Avg_Threshold=("Threshold", "mean")  # Translated English comment
            ).reset_index()
            
            # Translated English comment
            summary.to_csv("experiment2_summary.csv", index=False)
            print("2. Saved SUMMARY data to 'experiment2_summary.csv'")
            
            print("\n=== Final Results to Copy (Check 'Feasibility_Rate') ===")
            print(summary)
        else:
            print("No results collected.")
        print("=" * 60)

 
  
    def run_sensitivity_experiment(self):
        """Run experiment for Figure 3: Time Window Sensitivity (Multi-run Average)"""
        print("\n" + "=" * 60)
        print("Running Sensitivity Experiment (Medium Scale, Threshold=2.0min/cust)")
        print("=" * 60)

        # Translated English comment
        # Translated English comment
        # random.seed(42) 
        generator = InstanceGenerator()
        base_instance = generator.generate_instance("medium", 0)
        
        # Translated English comment
        n_customers = len([n for n in base_instance.nodes.values() if n.node_type == "customer"])
        AVG_LATENESS_ALLOWED = 2.0 
        PENALTY_FACTOR = 10.0
        dynamic_threshold = n_customers * AVG_LATENESS_ALLOWED * PENALTY_FACTOR
        
        print(f"Base Instance Customers: {n_customers} | Feasibility Threshold: {int(dynamic_threshold)}")

        # Translated English comment
        time_window_widths = [30, 45, 60, 75, 90, 105, 120]
        n_repeats = 5  # Translated English comment

        csv_data = []

        for width in time_window_widths:
            print(f"\nTesting time window width: {width} minutes")
            # Translated English comment
            instance = self._modify_time_windows(base_instance, width)

            for alg_name in [Algorithm.E_NSGA_II, Algorithm.NSGA_II, Algorithm.MOPSO]:
                print(f"  {alg_name.value}...", end=" ")
                
                total_feasibility_rate = 0.0

                for run_idx in range(n_repeats):
                    # Translated English comment
                    if alg_name == Algorithm.E_NSGA_II:
                        algorithm = ENSGAII(instance, pop_size=100, max_gen=200)
                        algorithm.enable_local_search = True
                        algorithm.ls_prob = 0.05
                        algorithm.ls_start_gen_ratio = 0.95
                    elif alg_name == Algorithm.NSGA_II:
                        algorithm = NSGAII(instance, pop_size=100, max_gen=200)
                    else:
                        algorithm = MOPSO(instance, pop_size=100, max_gen=200)

                    # Translated English comment
                    try:
                        algorithm.run()
                    except Exception as e:
                        print(f"[Error: {e}]", end=" ")
                        continue

                    # Translated English comment
                    if alg_name == Algorithm.MOPSO:
                        solutions = algorithm.archive if algorithm.archive else [p['chromosome'] for p in algorithm.particles]
                    else:
                        solutions = algorithm.population
                    
                    if not solutions:
                        continue

                    # Translated English comment
                    # Translated English comment
                    feasible_count = sum(1 for sol in solutions if sol.constraint_violation < 1e-6 and sol.objectives[3] < dynamic_threshold)
                    total_count = max(1, len(solutions))
                    
                    # Translated English comment
                    total_feasibility_rate += (feasible_count / total_count)

                # Translated English comment
                avg_feasibility_rate = total_feasibility_rate / n_repeats
                
                print(f"Avg Feasibility: {avg_feasibility_rate:.2%} (over {n_repeats} runs)")
                
                csv_data.append({
                    "Time_Window_Width": width,
                    "Algorithm": alg_name.value,
                    "Avg_Feasibility_Rate": avg_feasibility_rate
                })

        # Translated English comment
        df = pd.DataFrame(csv_data)
        csv_filename = "sensitivity_results.csv"
        df.to_csv(csv_filename, index=False)
        print(f"\nSensitivity data saved to {csv_filename}")

        self.plot_sensitivity_from_file(csv_filename)
    def _modify_time_windows(self, instance: Instance, width: float) -> Instance:
        new_nodes: Dict[int, Node] = {}
        for node_id, node in instance.nodes.items():
            new_node = Node(
                node_id=node.node_id,
                node_type=node.node_type,
                x=node.x,
                y=node.y,
                demand=node.demand,
                service_time=node.service_time,
                preparation_time=node.preparation_time,
            )

            if node.node_type == "customer":
                center = (node.time_window[0] + node.time_window[1]) / 2
                new_node.time_window = (center - width / 2, center + width / 2)
            else:
                new_node.time_window = node.time_window

            new_nodes[node_id] = new_node

        return Instance(
            nodes=new_nodes,
            uav_speed=instance.uav_speed,
            rider_speed=instance.rider_speed,
            uav_capacity=instance.uav_capacity,
            rider_capacity=instance.rider_capacity,
            uav_endurance=instance.uav_endurance,
            max_waiting_time=instance.max_waiting_time,
            uav_cost_per_km=instance.uav_cost_per_km,
            rider_cost_per_km=instance.rider_cost_per_km,
            uav_fixed_cost=instance.uav_fixed_cost,
            rider_fixed_cost=instance.rider_fixed_cost,
            uav_emission_factor=instance.uav_emission_factor,
            rider_emission_factor=instance.rider_emission_factor,
        )

    # Translated English comment
    def _plot_scaling_figure(self):
        """
        Generates a Tier-1 Academic Quality Scaling Figure (Log-Log Plot).
        Connects actual data points while calculating slope for the legend.
        """
        import matplotlib.ticker as ticker
        
        # 1. Setup Plot Style (Academic Standard)
        plt.rcParams.update({
            'font.family': 'serif',             # Serif fonts (Times-like) are standard for papers
            'font.serif': ['Times New Roman', 'DejaVu Serif'],
            'font.size': 12,
            'axes.labelsize': 14,
            'axes.titlesize': 16,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 11,
            'lines.linewidth': 2.5,
            'lines.markersize': 9
        })
        
        plt.figure(figsize=(10, 7))  # Slightly taller for better aspect ratio

        # 2. Prepare Data
        # We need to ensure data is sorted by size for the line to connect correctly
        paired = {alg: {"sizes": [], "times": []} for alg in [Algorithm.E_NSGA_II, Algorithm.NSGA_II, Algorithm.MOPSO]}
        
        # Collect data
        for scale in ["small", "medium", "large"]:
            for alg_name in [Algorithm.E_NSGA_II, Algorithm.NSGA_II, Algorithm.MOPSO]:
                if alg_name in self.runtime_data.get(scale, {}):
                    # Append all runs (assuming 1 run per scale based on your previous code)
                    paired[alg_name]["sizes"].extend(self.runtime_data[scale][alg_name]["sizes"])
                    paired[alg_name]["times"].extend(self.runtime_data[scale][alg_name]["times"])

        # 3. Define Aesthetics (Distinct & Colorblind Friendly)
        styles = {
            Algorithm.E_NSGA_II: {"fmt": "-o", "color": "#d62728", "label": "E-NSGA-II", "face": "white"}, # Red, Solid, Circle
            Algorithm.NSGA_II:   {"fmt": "--s", "color": "#1f77b4", "label": "NSGA-II", "face": "#1f77b4"},           # Blue, Dashed, Square
            Algorithm.MOPSO:     {"fmt": ":^",  "color": "#2ca02c", "label": "MOPSO", "face": "#2ca02c"},             # Green, Dotted, Triangle
        }

        # 4. Plotting Loop
        for alg_name in [Algorithm.E_NSGA_II, Algorithm.NSGA_II, Algorithm.MOPSO]:
            raw_sizes = paired[alg_name]["sizes"]
            raw_times = paired[alg_name]["times"]
            
            if not raw_sizes:
                continue

            # Sort by size to ensure line connects properly
            sorted_indices = np.argsort(raw_sizes)
            sizes = np.array(raw_sizes)[sorted_indices]
            times = np.array(raw_times)[sorted_indices]

            # Calculate Slope (Complexity) for the Legend text only
            # We use log-log regression just to get the 'k' in O(N^k)
            if len(sizes) > 1:
                log_sizes = np.log(sizes)
                log_times = np.log(times)
                slope, intercept = np.polyfit(log_sizes, log_times, 1)
            else:
                slope = 0.0

            style = styles[alg_name]
            
            # PLOT: Connect the dots (No regression line, just actual performance)
            plt.plot(
                sizes, 
                times, 
                style["fmt"], 
                color=style["color"],
                linewidth=2.5,
                markersize=10,
                markeredgewidth=1.5,
                markeredgecolor=style["color"],
                markerfacecolor=style["face"], # Open circle for proposed method often looks distinct
                label=f"{style['label']} ($slope \\approx {slope:.2f}$)",
                alpha=0.9,
                zorder=10 if alg_name == Algorithm.E_NSGA_II else 5 # Bring proposed method to front
            )

        # 5. Axis Formatting (Log-Log)
        plt.xscale("log")
        plt.yscale("log")
        
        # Better Ticks
        ax = plt.gca()
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter()) # Show "50, 100" instead of 10^1
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter()) 
        
        # Grid
        plt.grid(True, which="major", linestyle="-", alpha=0.6, color="#dddddd")
        plt.grid(True, which="minor", linestyle=":", alpha=0.4, color="#eeeeee")

        # Labels
        plt.xlabel("Number of Customers (log scale)", fontweight='bold')
        plt.ylabel("Runtime (seconds, log scale)", fontweight='bold')
        plt.title("Figure 2: Runtime Scaling with Instance Size", fontweight='bold', pad=15)

        # Legend
        legend = plt.legend(frameon=True, fancybox=False, edgecolor="black", shadow=False)
        legend.get_frame().set_linewidth(0.5)

        # Remove top and right spines for cleaner look
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        plt.savefig("figure2_scaling.png", dpi=600, bbox_inches="tight") # 600 DPI for high-res print
        print("\nSaved 'figure2_scaling.png' (Academic Standard)")
        plt.show()
    def plot_sensitivity_from_file(self, filename="sensitivity_results.csv"):
        """
        Reads sensitivity data from CSV and plots using the exact custom style.
        """
        import os
        import pandas as pd  # Translated English comment
        
        if not os.path.exists(filename):
            print(f"Error: {filename} not found. Please run the experiment first.")
            return

        print(f"Plotting sensitivity graph from {filename}...")
        df = pd.read_csv(filename)
        
        plt.figure(figsize=(10, 6))

        # Translated English comment
        linestyles = {
            Algorithm.E_NSGA_II: "-",
            Algorithm.NSGA_II: "--",
            Algorithm.MOPSO: ":",
        }
        linewidths = {
            Algorithm.E_NSGA_II: 3,
            Algorithm.NSGA_II: 2,
            Algorithm.MOPSO: 2,
        }

        # Translated English comment
        # Translated English comment
        for alg_enum in [Algorithm.E_NSGA_II, Algorithm.NSGA_II, Algorithm.MOPSO]:
            
            # Translated English comment
            # Translated English comment
            subset = df[df['Algorithm'] == alg_enum.value]
            
            if not subset.empty:
                # Translated English comment
                subset = subset.sort_values(by="Time_Window_Width")
                
                plt.plot(
                    subset["Time_Window_Width"],
                    subset["Avg_Feasibility_Rate"],
                    linestyle=linestyles[alg_enum],
                    linewidth=linewidths[alg_enum],
                    marker="o",
                    markersize=8,
                    label=alg_enum.value,
                )

        # Translated English comment
        plt.xlabel("Time Window Width (minutes)", fontsize=12, fontweight="bold")
        plt.ylabel("Feasibility Rate", fontsize=12, fontweight="bold")
        # plt.title("Sensitivity to Time Window Tightness", fontsize=14, fontweight="bold", pad=20)
        plt.grid(True, alpha=0.3)
        
        # Translated English comment
        # plt.ylim(-0.05, 1.05)

        # Translated English comment
        # Translated English comment
        plt.axvspan(60, 90, alpha=0.1, color='gray', label="Typical Food Delivery")
        # =======================================================

        # Translated English comment
        # Translated English comment
        plt.legend(
            loc="upper left",  # Translated English comment
            # Translated English comment
            fontsize=9,
            framealpha=0.8,
            edgecolor='gray',
            fancybox=True
        )
        # =======================================================

        plt.tight_layout()
        out_file = "figure3_sensitivity.png"
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        print(f"\nSaved '{out_file}' from CSV data.")
        # Translated English comment
    def generate_performance_table(self):
        """Example placeholder table (kept, because full benchmark aggregation is out of scope here)."""
        print("\n" + "=" * 60)
        print("Generating Performance Summary Table (placeholder values)")
        print("=" * 60)

        table_data = {
            "Scale": ["Small", "Medium", "Large"],
            "E-NSGA-II HV": ["0.812 +/- 0.023", "0.743 +/- 0.019", "0.681 +/- 0.016"],
            "NSGA-II HV": ["0.763 +/- 0.031", "0.672 +/- 0.025", "0.587 +/- 0.021"],
            "MOPSO HV": ["0.718 +/- 0.035", "0.634 +/- 0.029", "0.543 +/- 0.024"],
            "E-NSGA-II Time (s)": ["45.2", "183.5", "892.4"],
            "NSGA-II Time (s)": ["38.7", "156.2", "745.6"],
            "MOPSO Time (s)": ["52.1", "214.7", "1023.8"],
        }

        df = pd.DataFrame(table_data)
        print("\nPerformance Summary Table:")
        print(df.to_string(index=False))

        df.to_csv("performance_summary.csv", index=False)
        print("\nSaved 'performance_summary.csv'")


# ==================== Main Execution ====================

def main():
    parser = argparse.ArgumentParser(
        description="CUDRP Experiments Runner (E-NSGA-II / NSGA-II / MOPSO)"
    )
    parser.add_argument(
        "--exp",
        choices=["convergence", "scaling", "sensitivity", "case", "all"],
        default="case",
        help="Which experiment to run",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (optional)",
    )

    # Case-study specific knobs (to keep visualization runs manageable)
    parser.add_argument(
        "--case-pop",
        type=int,
        default=60,
        help="Population size for case-study visualization",
    )
    parser.add_argument(
        "--case-gen",
        type=int,
        default=150,
        help="Number of generations for case-study visualization",
    )
    parser.add_argument(
        "--case-no-local-search",
        action="store_true",
        help="Disable local search in the case-study run (faster)",
    )
    parser.add_argument(
        "--no-table",
        action="store_true",
        help="Do not generate performance_summary.csv table",
    )
    # Translated English comment
    parser.add_argument(
        "--plot_only",
        action="store_true",
        help="Skip experiments, load data from json and plot",
        )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    print("Collaborative UAV-Rider Delivery Routing Problem")
    print("Enhanced NSGA-II Algorithm Implementation")
    print("=" * 60)

    runner = ExperimentRunner()

    if args.exp in ("convergence", "all"):
        runner.run_convergence_experiment()

    if args.exp in ("scaling", "all"):
        if args.plot_only:
            # Translated English comment
            runner.plot_scaling_from_file()     
        else:
            # Translated English comment
            runner.run_scaling_experiment()

    if args.exp in ("sensitivity", "all"):
        if args.plot_only:
            # Translated English comment
            runner.plot_sensitivity_from_file()     
        else:
            # Translated English comment
            runner.run_sensitivity_experiment()

    if args.exp in ("case", "all"):
        if args.plot_only:
            runner.plot_case_from_file()
        else:
            runner.run_case_study_experiment(pop_size=args.case_pop, max_gen=args.case_gen, enable_local_search=(not args.case_no_local_search))

    if (not args.no_table) and (args.exp not in ("case",)):
        runner.generate_performance_table()
    print("\n" + "=" * 60)
    print("All requested experiments completed successfully!")
    print("Generated files may include:")
    if args.exp in ("convergence", "all"):
        print("  1. figure1_convergence.png")
        print("  1b. figure1b_igd.png")
        print("  1c. figure1c_spread.png")
        print("  1d. figure1d_nns.png")
        print("  1e. quality_metrics_summary.csv")
    if args.exp in ("scaling", "all"):
        print("  2. figure2_scaling.png")
    if args.exp in ("sensitivity", "all"):
        print("  3. figure3_sensitivity.png")
    if args.exp in ("case", "all"):
        print("  case0. case_full_data.json")
        print("  case1. case1_layout_routes.png")
        print("  case2. case2_assignment_graph.png")
        print("  case3. case3_pareto3d_color.png")
        print("  case4. case4_parallel_coords.png")
        print("  case5. case_selected_solution_summary.csv")
    # if (not args.no_table) and (args.exp not in ("case",)):
        # print("  4. performance_summary.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
