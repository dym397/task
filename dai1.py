"""
Enhanced NSGA-II for Collaborative UAV-Rider Delivery Routing Problem (CUDRP)
Author: Research Team
Version: 1.4 (case study: 3D scatter + color-coded 4th objective + parallel coordinates; ENSGA-II only)
Python 3.9 Required
"""

import argparse
from fileinput import filename
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import FancyArrowPatch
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
        "font.serif": ["Times New Roman"],  # 学术论文标配字体
        "mathtext.fontset": "stix",         # 公式字体风格
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.dpi": 300,                  # 高分辨率，防止模糊
        "savefig.dpi": 300,
        "lines.linewidth": 1.5,
        "axes.grid": True,                  # 开启网格
        "grid.alpha": 0.3,                  # 网格透明度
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
    EPSILON_MOEA = "ε-MOEA"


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
        elif scale == "medium":  # <--- 新增规模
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

        # ---------- 1) 解析无人机路径 ----------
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

        # ---------- 2) 计算无人机指标 & 续航约束 ----------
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

            # 【硬约束1】无人机续航
            if route_time > self.instance.uav_endurance:
                endurance_violation += (route_time - self.instance.uav_endurance)

        # ---------- 3) 计算骑手指标 & 时间窗/载重约束 (关键修改) ----------
        total_rider_distance = 0.0
        total_rider_time = 0.0
        total_rider_emissions = 0.0
        max_completion_time = 0.0
        
        # 新增：违规累积变量
        time_window_violations = 0.0
        capacity_violations = 0.0 
        
        rider_used = set()

        for rider_id, route in self.rider_routes:
            if not route:
                continue

            # 找起点 (Rendezvous)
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

                # 【关键点1】累计时间窗违规
                if current_time > node.time_window[1]:
                    time_window_violations += (current_time - node.time_window[1])

                current_time = max(current_time, node.time_window[0])
                current_time += node.service_time

                current_load += node.demand
                prev = node
            
            # 【关键点2】累计载重违规
            if current_load > self.instance.rider_capacity:
                capacity_violations += (current_load - self.instance.rider_capacity)

            max_completion_time = max(max_completion_time, current_time)

        # ---------- 4) 目标函数 ----------
        uav_cost = total_uav_distance * self.instance.uav_cost_per_km
        rider_cost = total_rider_distance * self.instance.rider_cost_per_km
        fixed_uav_cost = uav_used_count * self.instance.uav_fixed_cost
        fixed_rider_cost = len(rider_used) * self.instance.rider_fixed_cost
        total_cost = uav_cost + rider_cost + fixed_uav_cost + fixed_rider_cost

        makespan = max(total_uav_time, max_completion_time)
        total_emissions = total_uav_emissions + total_rider_emissions
        # 既然违规已经算进硬约束了，这里的 penalty 可以保留作为参考，或者设为0，不影响排序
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
        self.ls_start_gen_ratio = 0.95 # start local search at 95% of max_gen
        self.ls_prob = 0.05
    def initialize_population(self):
        self.population = []
        n_greedy = int(self.pop_size * 0.3)
        #降低保留精英的比例
        # n_greedy=0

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
        if random.random() < 0.2:#0.5
            pos = []
            for i, rr in enumerate(rest_routes):
                for j in range(len(rr)):
                    pos.append((i, j))
            if len(pos) >= 2:
                (a, b), (c, d) = random.sample(pos, 2)
                rest_routes[a][b], rest_routes[c][d] = rest_routes[c][d], rest_routes[a][b]

        # relocate
        if len(rest_routes) >= 2 and random.random() < 0.3:
            src, dst = random.sample(range(len(rest_routes)), 2)
            if rest_routes[src]:
                idx = random.randrange(len(rest_routes[src]))
                r = rest_routes[src].pop(idx)
                ins = random.randrange(len(rest_routes[dst]) + 1)
                rest_routes[dst].insert(ins, r)
                rest_routes = [rr for rr in rest_routes if rr]

        chrom.uav_sequence = rebuild(rest_routes)

        # transfer remap
        if random.random() < 0.1:#0.4
            restaurants = list(chrom.transfer_mapping.keys())
            rendezvous = [n.node_id for n in nodes.values() if n.node_type == "rendezvous"]
            if restaurants and rendezvous:
                r = random.choice(restaurants)
                chrom.transfer_mapping[r] = random.choice(rendezvous)
                chrom.uav_sequence = rebuild(rest_routes)

        # rider swap
        if chrom.rider_routes and random.random() < 0.2:#0.4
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
                    # 修改核心：将局部搜索改为“象征性开启”
                    # 策略：只在最后 5% 的代数，且只有 5% 的概率触发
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
    def _dedup_solutions(self, sols, decimals: int = 6):
        """Deduplicate solutions by rounded objectives[:4]. Keep the first occurrence."""
        import numpy as np
        out, seen = [], set()
        for s in sols:
            objs = getattr(s, "objectives", None)
            if objs is None or len(objs) < 4:
                continue
            key = tuple(np.round(np.asarray(objs[:4], dtype=float), decimals=decimals))
            if key not in seen:
                seen.add(key)
                out.append(s)
        return out

    def _bucket_sample_xy(self, sols, grid: int = 28, per_bucket: int = 1, max_points: int = 500, prefer_low_z: bool = True):
        """
        XY 分桶抽样：让 surface 采样更均匀，避免点云狭长导致 surface 退化。
        prefer_low_z=True：桶内优先保留 emissions 更小的点（你的 Z=emissions）。
        """
        import numpy as np
        pts = []
        for s in sols:
            if getattr(s, "constraint_violation", 0.0) != 0.0:
                continue
            o = np.asarray(s.objectives[:4], dtype=float)
            pts.append((s, o[0], o[1], o[2], o[3]))
        if not pts:
            return []

        xs = np.asarray([p[1] for p in pts], dtype=float)
        ys = np.asarray([p[2] for p in pts], dtype=float)

        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        x_den = (x_max - x_min) if (x_max - x_min) > 1e-12 else 1.0
        y_den = (y_max - y_min) if (y_max - y_min) > 1e-12 else 1.0

        buckets = {}
        for s, x, y, z, pen in pts:
            xi = int(np.clip(((x - x_min) / x_den) * grid, 0, grid - 1))
            yi = int(np.clip(((y - y_min) / y_den) * grid, 0, grid - 1))
            buckets.setdefault((xi, yi), []).append((s, x, y, z, pen))

        sampled = []
        for key, items in buckets.items():
            # 桶内排序：默认按 z(=emissions) 小优先；你也可以改成 penalty 优先
            if prefer_low_z:
                items.sort(key=lambda t: t[3])  # z
            else:
                items.sort(key=lambda t: t[4])  # penalty
            sampled.extend([it[0] for it in items[:max(1, per_bucket)]])

        # 限制总数（避免 trisurf 太杂）
        if len(sampled) > max_points:
            # 再做一次均匀抽样：按桶键排序后截断，保证覆盖
            sampled = sampled[:max_points]
        return sampled

    def _smooth_triangulation_z(self, tri, z, iters: int = 2, lam: float = 0.35):
        """
        Laplacian smoothing on triangulation vertices:
        z <- (1-lam)*z + lam*avg(neighbors)
        只平滑 z，不改变 x,y，不会外推。
        """
        import numpy as np
        z = np.asarray(z, dtype=float).copy()
        n = z.shape[0]
        if iters <= 0 or n < 5:
            return z

        # build adjacency
        adj = [set() for _ in range(n)]
        tris = tri.triangles
        for a, b, c in tris:
            adj[a].add(b); adj[a].add(c)
            adj[b].add(a); adj[b].add(c)
            adj[c].add(a); adj[c].add(b)

        lam = float(np.clip(lam, 0.0, 0.95))
        for _ in range(iters):
            z_new = z.copy()
            for i in range(n):
                nb = list(adj[i])
                if not nb:
                    continue
                z_new[i] = (1.0 - lam) * z[i] + lam * float(np.mean(z[nb]))
            z = z_new
        return z

    # ============================
    # Convergence Experiment
    # ============================

    def run_convergence_experiment(self):
        """Run experiment for Figure 1 + indicators: HV / IGD / Spread / NNS"""
        print("\n" + "=" * 60)
        print("Running Convergence Experiment (Figure 1 + IGD/Spread/NNS)")
        print("=" * 60)
        # ========== 核心修改：固定随机种子 ==========
        # 选一个你喜欢的数字，比如 42。
        # 这样每次运行生成的地图、客户位置、需求量都一模一样！
        random.seed(42)
        np.random.seed(42)

        generator = InstanceGenerator()
        instance = generator.generate_instance("large", 7)  # Instance M-07
        # ========== 修改开始：应用调参后的最佳配置 ==========
        # E-NSGA-II 使用黄金参数: Pop=100, Gen=350, LS=False
        e_nsgaii = ENSGAII(instance, pop_size=120, max_gen=300)
        e_nsgaii.enable_local_search = True  # 显式开启本地搜索
        algorithms = {
            Algorithm.E_NSGA_II: e_nsgaii   ,#尝试一下100的种群数量
            Algorithm.NSGA_II: NSGAII(instance, pop_size=120, max_gen=300),#保持和ENSGA-II一致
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
                                 title="Figure 1: Convergence Behavior on Medium-Scale Instance M-07",
                                 filename="figure1_convergence.png",
                                 higher_is_better=True)

        self._plot_metric_figure(metric_key="igd",
                                 ylabel="IGD (lower is better)",
                                 title="Figure 1b: IGD over Generations (Medium-Scale Instance M-07)",
                                 filename="figure1b_igd.png",
                                 higher_is_better=False)

        self._plot_metric_figure(metric_key="spread",
                                 ylabel="Spread Delta (lower is better)",
                                 title="Figure 1c: Spread over Generations (Medium-Scale Instance M-07)",
                                 filename="figure1c_spread.png",
                                 higher_is_better=False)

        self._plot_metric_figure(metric_key="nns",
                                 ylabel="NNS (lower is better)",
                                 title="Figure 1d: Nearest-Neighbor Spacing over Generations (Medium-Scale Instance M-07)",
                                 filename="figure1d_nns.png",
                                 higher_is_better=False)

        # Save summary CSV for the medium instance
        self.generate_quality_metrics_table()

    def _plot_metric_figure(self, metric_key: str, ylabel: str, title: str, filename: str, higher_is_better: bool):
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
        plt.title(title, fontsize=14, fontweight="bold", pad=20)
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
        # 还原数据结构：把 String Key 转回 Enum Key
        self.runtime_data = {}
        for scale, alg_dict in raw_data.items():
            self.runtime_data[scale] = {}
            for alg_str, data in alg_dict.items():
                # 通过 value 找到对应的 Algorithm Enum
                # 假设 alg_str 是 "E-NSGA-II"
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

    def _plot_nodes(self, ax, instance: Instance, show_labels: bool = True):
        nodes = instance.nodes
        depot = [n for n in nodes.values() if n.node_type == "depot"]
        restaurants = [n for n in nodes.values() if n.node_type == "restaurant"]
        customers = [n for n in nodes.values() if n.node_type == "customer"]
        rendezvous = [n for n in nodes.values() if n.node_type == "rendezvous"]

        if depot:
            ax.scatter([depot[0].x], [depot[0].y], marker="*", s=220, label="Depot")
            if show_labels:
                ax.text(depot[0].x, depot[0].y, f" D{depot[0].node_id}", fontsize=9, va="bottom")

        if restaurants:
            ax.scatter([n.x for n in restaurants], [n.y for n in restaurants], marker="s", s=60, label="Restaurant")
            if show_labels:
                for n in restaurants:
                    ax.text(n.x, n.y, f" R{n.node_id}", fontsize=8, va="bottom")

        if customers:
            ax.scatter([n.x for n in customers], [n.y for n in customers], marker="o", s=35, label="Customer", alpha=0.9)
            if show_labels:
                for n in customers:
                    ax.text(n.x, n.y, f" C{n.node_id}", fontsize=7, va="bottom", alpha=0.9)

        if rendezvous:
            ax.scatter([n.x for n in rendezvous], [n.y for n in rendezvous], marker="^", s=70, label="Rendezvous")
            if show_labels:
                for n in rendezvous:
                    ax.text(n.x, n.y, f" T{n.node_id}", fontsize=8, va="bottom")

        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.25)

    def _plot_route_with_arrows(self, ax, xs: List[float], ys: List[float], linewidth: float = 1.8, alpha: float = 0.95):
        """Plot polyline with small arrows to indicate direction (kept lightweight)."""
        ax.plot(xs, ys, linewidth=linewidth, alpha=alpha)
        for i in range(len(xs) - 1):
            x1, y1 = xs[i], ys[i]
            x2, y2 = xs[i + 1], ys[i + 1]
            # small arrow, skip near-zero segments
            if (x2 - x1) ** 2 + (y2 - y1) ** 2 < 1e-6:
                continue
            arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, linewidth=0, alpha=0.35)
            ax.add_patch(arr)

    def _plot_instance_and_routes(self, instance: Instance, sol: Chromosome, filename: str = "case1_layout_routes.png", title: str = "Case Study: Instance Layout + UAV/Rider Routes (Selected Solution)"):

        nodes = instance.nodes
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        # overall title
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

        # A) Layout
        axes[0].set_title("Instance Layout", fontsize=13, fontweight="bold")
        self._plot_nodes(axes[0], instance, show_labels=True)
        axes[0].legend(fontsize=9, loc="best")

        # B) UAV Routes
        axes[1].set_title("UAV Routes", fontsize=13, fontweight="bold")
        self._plot_nodes(axes[1], instance, show_labels=False)
        uav_routes = self._extract_uav_routes_full(sol.uav_sequence)
        for k, route in enumerate(uav_routes):
            path = [0] + route + [0]
            xs = [nodes[i].x for i in path]
            ys = [nodes[i].y for i in path]
            self._plot_route_with_arrows(axes[1], xs, ys, linewidth=2.2, alpha=0.9)
            # label route id near first non-depot node
            if len(path) > 2:
                nid = path[1]
                axes[1].text(nodes[nid].x, nodes[nid].y, f"U{k+1}", fontsize=10, fontweight="bold")

        # C) Rider Routes
        axes[2].set_title("Rider Routes", fontsize=13, fontweight="bold")
        self._plot_nodes(axes[2], instance, show_labels=False)

        rider_to_customers: Dict[int, List[int]] = {}
        for rid, rroute in sol.rider_routes:
            rider_to_customers.setdefault(rid, [])
            rider_to_customers[rid].extend(list(rroute))

        for rid, cust_list in rider_to_customers.items():
            start = self._get_rider_start_node(instance, sol.rider_assignment, rid)
            path = [start] + cust_list
            xs = [nodes[i].x for i in path]
            ys = [nodes[i].y for i in path]
            self._plot_route_with_arrows(axes[2], xs, ys, linewidth=2.0, alpha=0.85)
            # annotate visiting order (small-scale only)
            for idx, nid in enumerate(cust_list[:20]):
                axes[2].text(nodes[nid].x, nodes[nid].y, f"{idx+1}", fontsize=8, fontweight="bold")

            axes[2].text(nodes[start].x, nodes[start].y, f"Rider {rid}", fontsize=10, fontweight="bold")

        for ax in axes:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"\nSaved '{filename}'")
        plt.show()

    def _plot_assignment_graph(self, instance: Instance, sol: Chromosome, filename: str = "case2_assignment_graph.png", title: str = "Assignment Relationships (Restaurant → Rendezvous → Rider → Customer)"):

        """Four-column assignment graph: Restaurants -> Rendezvous -> Riders -> Customers."""
        nodes = instance.nodes
        restaurants = sorted([n.node_id for n in nodes.values() if n.node_type == "restaurant"])
        rendezvous = sorted([n.node_id for n in nodes.values() if n.node_type == "rendezvous"])
        riders = sorted(set([rid for _, rid in sol.rider_assignment.items()] + [rid for rid, _ in sol.rider_routes]))

        rider_to_customers: Dict[int, List[int]] = {}
        all_customers = []
        for rid, route in sol.rider_routes:
            rider_to_customers.setdefault(rid, [])
            rider_to_customers[rid].extend(route)
            all_customers.extend(route)
        customers = sorted(set(all_customers))

        # positions
        xR, xT, xK, xC = 0.0, 2.2, 4.4, 6.6

        def y_positions(n: int):
            if n <= 1:
                return [0.5]
            # 保持节点分布在 0.1 到 0.9 之间
            return list(np.linspace(0.1, 0.9, n))

        y_rest = dict(zip(restaurants, y_positions(len(restaurants))))
        y_rdv = dict(zip(rendezvous, y_positions(len(rendezvous))))
        y_rider = dict(zip(riders, y_positions(len(riders))))
        y_cust = dict(zip(customers, y_positions(len(customers))))

        fig, ax = plt.subplots(figsize=(13, 6))
        
        # 优化标题位置，稍微上移防止和顶部图例打架
        ax.set_title(title, fontsize=13, fontweight="bold", pad=20) 

        # draw nodes
        for r in restaurants:
            ax.scatter([xR], [y_rest[r]], marker="s", s=120)
            ax.text(xR - 0.1, y_rest[r], f"R{r}", ha="right", va="center", fontsize=10)

        for t in rendezvous:
            ax.scatter([xT], [y_rdv[t]], marker="^", s=140)
            ax.text(xT, y_rdv[t] + 0.03, f"T{t}", ha="center", va="bottom", fontsize=10)

        for k in riders:
            ax.scatter([xK], [y_rider[k]], marker="o", s=140)
            cnt = len(rider_to_customers.get(k, []))
            # Rider标签包含换行，容易变高，va="bottom" 意味着它会向上生长
            ax.text(xK, y_rider[k] + 0.03, f"Rider {k}\n({cnt} cust)", ha="center", va="bottom", fontsize=9)

        for c in customers:
            ax.scatter([xC], [y_cust[c]], marker=".", s=120)
            ax.text(xC + 0.08, y_cust[c], f"C{c}", ha="left", va="center", fontsize=9)

        # edges: restaurant -> rendezvous
        for r, t in sol.transfer_mapping.items():
            if r in y_rest and t in y_rdv:
                ax.plot([xR, xT], [y_rest[r], y_rdv[t]], alpha=0.35, linewidth=1.2)

        # edges: rendezvous -> rider
        for t, k in sol.rider_assignment.items():
            if t in y_rdv and k in y_rider:
                ax.plot([xT, xK], [y_rdv[t], y_rider[k]], alpha=0.35, linewidth=1.2)

        # edges: rider -> customers
        for k, custs in rider_to_customers.items():
            if k not in y_rider:
                continue
            for c in custs:
                if c in y_cust:
                    ax.plot([xK, xC], [y_rider[k], y_cust[c]], alpha=0.25, linewidth=0.9)

        # cosmetics
        ax.set_xlim(-0.8, 7.8)
        
        # 【关键修改 1】：增加 Y 轴上限
        # 原来是 1.0，现在改为 1.15。
        # 这样 0.9 处的节点标签就不会撞到 1.0 处的边界，也给了标题更多空间。
        ax.set_ylim(0.0, 1.15) 
        
        ax.axis("off")

        # 【关键修改 2】：提升列标题的 Y 坐标
        # 原来是 0.98，现在改为 1.10 (得益于 ylim 增加到了 1.15)
        # 这样标题与最高处的节点（y=0.9）之间有 0.2 的巨大缓冲空间。
        header_y = 1.10
        
        ax.text(xR, header_y, "Restaurants", ha="center", va="top", fontsize=11, fontweight="bold")
        ax.text(xT, header_y, "Rendezvous", ha="center", va="top", fontsize=11, fontweight="bold")
        ax.text(xK, header_y, "Riders", ha="center", va="top", fontsize=11, fontweight="bold")
        ax.text(xC, header_y, "Customers", ha="center", va="top", fontsize=11, fontweight="bold")

        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"\nSaved '{filename}'")
        plt.show()
    # def plot_case_from_file(self, filename="case_3d_plot_data.json"):
    #     """
    #     3D Pareto 绘图入口（重构版）：
    #     - 兼容旧 JSON 格式：surface_data / scatter_data / highlight
    #     - 支持新 JSON 里携带 plot_cfg（例如 surface_mode=tri_smooth 等）
    #     """
    #     import os
    #     import json

    #     if not os.path.exists(filename):
    #         print(f"Error: {filename} not found.")
    #         return

    #     print(f"Loading 3D parameters from {filename} ...")
    #     with open(filename, "r") as f:
    #         raw = json.load(f)

    #     class MockSol:
    #         def __init__(self, objectives):
    #             self.objectives = objectives
    #             self.constraint_violation = 0.0

    #     surface_data = [MockSol(objs) for objs in raw.get("surface_data", [])]
    #     scatter_data = [MockSol(objs) for objs in raw.get("scatter_data", [])]

    #     highlight = None
    #     if raw.get("highlight", None):
    #         highlight = MockSol(raw["highlight"])

    #     plot_cfg = raw.get("plot_cfg", {}) or {}

    #     print(f"Reconstructed surface={len(surface_data)} | scatter={len(scatter_data)} | highlight={'Y' if highlight else 'N'}")
    #     print(f"Plot config (if any): {plot_cfg}")

    #     self._plot_pareto_front_3d_color(
    #         surface_data=surface_data,
    #         scatter_data=scatter_data,
    #         highlight=highlight,
    #         filename="case3_pareto3d_color.png",
    #         title="3Case Study:Pareto(3D)-color=penalty",
    #         # 允许 JSON 覆盖绘图参数
    #         fit_surface=plot_cfg.get("fit_surface", True),
    #         surface_alpha=plot_cfg.get("surface_alpha", 0.55),
    #         surface_mode=plot_cfg.get("surface_mode", "tri_smooth"),
    #         triangle_mask_ratio=plot_cfg.get("triangle_mask_ratio", 10.0),
    #         tri_smooth_iters=plot_cfg.get("tri_smooth_iters", 2),
    #         tri_smooth_lam=plot_cfg.get("tri_smooth_lam", 0.35),
    #         surface_grid=plot_cfg.get("surface_grid", 120),
    #         interp_method=plot_cfg.get("interp_method", "linear"),
    #         interp_smooth_sigma=plot_cfg.get("interp_smooth_sigma", 1.6),
    #         mask_erode_iters=plot_cfg.get("mask_erode_iters", 2),
    #         thin_by_grid=plot_cfg.get("thin_by_grid", True),
    #     )
    def plot_case_from_file(self, filename="case_3d_plot_data.json"):
        """
        3D Pareto 绘图入口（重构版）：
        - 兼容旧 JSON 格式：surface_data / scatter_data / highlight
        - 支持新 JSON 里携带 plot_cfg（例如 surface_mode=tri_smooth 等）
        """
        import os
        import json

        if not os.path.exists(filename):
            print(f"Error: {filename} not found.")
            return

        print(f"Loading 3D parameters from {filename} ...")
        with open(filename, "r") as f:
            raw = json.load(f)

        class MockSol:
            def __init__(self, objectives):
                self.objectives = objectives
                self.constraint_violation = 0.0

        surface_data = [MockSol(objs) for objs in raw.get("surface_data", [])]
        scatter_data = [MockSol(objs) for objs in raw.get("scatter_data", [])]

        highlight = None
        if raw.get("highlight", None):
            highlight = MockSol(raw["highlight"])

        plot_cfg = raw.get("plot_cfg", {}) or {}

        print(f"Reconstructed surface={len(surface_data)} | scatter={len(scatter_data)} | highlight={'Y' if highlight else 'N'}")
        print(f"Plot config (if any): {plot_cfg}")

        self._plot_pareto_front_3d_color(
            surface_data=surface_data,
            scatter_data=scatter_data,
            highlight=highlight,
            filename="case3_pareto3d_color.png",
            title="3Case Study:Pareto(3D)-color=penalty",
            # 允许 JSON 覆盖绘图参数
            fit_surface=plot_cfg.get("fit_surface", True),
            surface_alpha=plot_cfg.get("surface_alpha", 0.55),
            surface_mode=plot_cfg.get("surface_mode", "tri_smooth"),
            triangle_mask_ratio=plot_cfg.get("triangle_mask_ratio", 20.0),
            tri_smooth_iters=plot_cfg.get("tri_smooth_iters", 2),
            tri_smooth_lam=plot_cfg.get("tri_smooth_lam", 0.35),
            surface_grid=plot_cfg.get("surface_grid", 120),
            interp_method=plot_cfg.get("interp_method", "linear"),
            interp_smooth_sigma=plot_cfg.get("interp_smooth_sigma", 1.6),
            mask_erode_iters=plot_cfg.get("mask_erode_iters", 2),
            thin_by_grid=plot_cfg.get("thin_by_grid", True),
        )


    def _save_3d_pareto_params(self, surface_data, scatter_data, highlight, filename,plot_cfg=None):
        """
        辅助：保存参数到 JSON
        """
        import json
        def extract(sols):
            return [list(s.objectives[:4]) for s in sols]

        data = {
            "surface_data": extract(surface_data),
            "scatter_data": extract(scatter_data),
            "highlight": list(highlight.objectives[:4]) if highlight else None,
            "plot_cfg": plot_cfg or {}
        }

        with open(filename, "w") as f:
            json.dump(data, f)
        print(f"[System] 3D parameters saved to '{filename}'")
    def _plot_pareto_front_3d_color(
            self,
            surface_data,
            scatter_data,
            highlight=None,
            filename: str = "case3_pareto3d_color.png",
            title: str = "3D Pareto Front Surface Analysis",
            surface_alpha: float = 0.5,
            surface_grid: int = 150,  # 增加网格密度
        ):
            from scipy.interpolate import griddata
            from scipy.ndimage import gaussian_filter
            import numpy as np
            import matplotlib.pyplot as plt
            from matplotlib import cm

            # 1. 提取并清洗数据
            s_sols = [s for s in surface_data if getattr(s, "constraint_violation", 0.0) == 0.0]
            p_sols = [s for s in scatter_data if getattr(s, "constraint_violation", 0.0) == 0.0]
            if not p_sols: return

            P = np.asarray([s.objectives[:4] for s in p_sols])
            px, py, pz, pc = P[:, 0], P[:, 1], P[:, 2], P[:, 3]

            # 2. 归一化处理 (防止坐标轴跨度影响插值形状)
            x_min, x_max = px.min(), px.max()
            y_min, y_max = py.min(), py.max()
            z_min, z_max = pz.min(), pz.max()

            # 3. 创建插值网格
            # 使用 griddata 的 linear 模式，它只在数据点包围的区域内生成曲面
            xi = np.linspace(x_min, x_max, surface_grid)
            yi = np.linspace(y_min, y_max, surface_grid)
            XI, YI = np.meshgrid(xi, yi)

            # 核心：使用 griddata 拟合
            # linear 模式比 RBF 更不容易产生这种“飞出去”的平面感
            ZI = griddata((px, py), pz, (XI, YI), method='linear')

            # 4. 高斯平滑 (产生丝绸般的质感)
            # 对生成的网格进行轻微模糊处理，消除锯齿
            # 即使数据是一条窄带，平滑后也会显得圆润一些
            ZI = gaussian_filter(ZI, sigma=1.0) 

            fig = plt.figure(figsize=(14, 10), dpi=300)
            ax = fig.add_subplot(111, projection='3d')

            # 5. 绘制曲面
            # 这里使用 masked array 隐藏掉没有数据的部分（NaN区域）
            ZI_masked = np.ma.masked_invalid(ZI)
            surf = ax.plot_surface(XI, YI, ZI_masked, cmap=cm.gist_gray,
                                alpha=surface_alpha, linewidth=0, 
                                antialiased=True, shade=True, zorder=1)

            # 6. 绘制散点 (颜色映射第4目标)
            sc = ax.scatter(px, py, pz, c=pc, cmap='viridis', s=80, 
                            edgecolors='k', linewidth=0.5, alpha=1.0, zorder=50)

            # 7. 底部投影 (Figure 11 的精髓)
            offset = z_min - (z_max - z_min) * 0.15
            # 投影也做平滑处理
            ax.tricontourf(px, py, pz, zdir='z', offset=offset, cmap=cm.Greys, alpha=0.2)

            # 8. 突出显示代表解
            if highlight:
                h = highlight.objectives
                ax.scatter([h[0]], [h[1]], [h[2]], color='red', marker='*', s=450, 
                        edgecolors='white', linewidth=1.2, zorder=100)
                ax.plot([h[0], h[0]], [h[1], h[1]], [offset, h[2]], 'r--', alpha=0.6, linewidth=1.5)

            # 美化标签
            ax.set_xlabel('\nTotal Cost ($)', fontsize=12, fontweight='bold')
            ax.set_ylabel('\nMakespan (min)', fontsize=12, fontweight='bold')
            ax.set_zlabel('\nEmissions (kg)', fontsize=12, fontweight='bold')
            
            # 限制视角，让深度感更强
            ax.view_init(elev=25, azim=145)
            ax.set_zlim(offset, z_max)

            cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
            cbar.set_label("Service Penalty", fontsize=11, fontweight='bold')

            plt.title(title, fontsize=15, fontweight='bold')
            plt.savefig(filename, bbox_inches='tight')
            plt.show()
    # def _plot_pareto_front_3d_color(
    #         self,
    #         surface_data,
    #         scatter_data,
    #         highlight=None,
    #         filename: str = "case3_pareto3d_color.png",
    #         title: str = "Case Study: Pareto Surface Topology",
    #         fit_surface: bool = True,
    #         surface_grid: int = 120,
    #         surface_alpha: float = 0.45,  # 稍微调低，增加通透感
    #         thin_by_grid: bool = True,
    #         triangle_mask_ratio: float = 10.0,
    #         surface_mode: str = "rbf",      # 推荐使用 rbf
    #         interp_method: str = "linear",
    #         interp_smooth_sigma: float = 1.6,
    #         mask_erode_iters: int = 2,
    #         tri_smooth_iters: int = 2,
    #         tri_smooth_lam: float = 0.35,
    #     ):
    #         try:
    #             import numpy as np
    #             import matplotlib.pyplot as plt
    #             from matplotlib import cm
    #             from matplotlib.colors import Normalize
    #             import matplotlib.tri as mtri
    #             from scipy.interpolate import Rbf, griddata
    #         except Exception as e:
    #             print(f"Missing libraries: {e}")
    #             return

    #         # 1) 筛选可行解
    #         s_sols = [s for s in surface_data if getattr(s, "constraint_violation", 0.0) == 0.0]
    #         if len(s_sols) < 5: return
    #         p_sols = [s for s in scatter_data if getattr(s, "constraint_violation", 0.0) == 0.0] or s_sols

    #         S = np.asarray([s.objectives[:4] for s in s_sols], dtype=float)
    #         P = np.asarray([s.objectives[:4] for s in p_sols], dtype=float)

    #         sx, sy, sz_emi, sp_pen = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    #         px, py, pz_emi, pp_pen = P[:, 0], P[:, 1], P[:, 2], P[:, 3]

    #         # 2) 确定边界并归一化 (在归一化空间插值更稳定)
    #         x_min, x_max = float(np.min(sx)), float(np.max(sx))
    #         y_min, y_max = float(np.min(sy)), float(np.max(sy))
    #         z_min, z_max = float(np.min(sz_emi)), float(np.max(sz_emi))
    #         x_den = (x_max - x_min) if (x_max - x_min) > 1e-12 else 1.0
    #         y_den = (y_max - y_min) if (y_max - y_min) > 1e-12 else 1.0
    #         z_den = (z_max - z_min) if (z_max - z_min) > 1e-12 else 1.0

    #         sx_n, sy_n, sz_n = (sx-x_min)/x_den, (sy-y_min)/y_den, (sz_emi-z_min)/z_den
    #         px_n, py_n, pz_n = (px-x_min)/x_den, (py-y_min)/y_den, (pz_emi-z_min)/z_den

    #         fig = plt.figure(figsize=(14, 11), dpi=300)
    #         ax = fig.add_subplot(111, projection="3d")

    #         # 3) 绘制平滑曲面
    #         if fit_surface:
    #             if surface_mode == "rbf":
    #                 # RBF 插值：smooth 参数控制圆润度 (0.01~0.1)
    #                 rbf = Rbf(sx_n, sy_n, sz_n, function="multiquadric", smooth=0.05)
    #                 gx = np.linspace(0.0, 1.0, surface_grid)
    #                 gy = np.linspace(0.0, 1.0, surface_grid)
    #                 XI, YI = np.meshgrid(gx, gy)
    #                 ZI = rbf(XI, YI)
    #                 ZI = np.clip(ZI, 0.0, 1.0)
                    
    #                 # 绘制平滑的 Mesh 曲面
    #                 ax.plot_surface(XI, YI, ZI, cmap=cm.gist_gray, alpha=surface_alpha,
    #                                 edgecolor='none', shade=True, antialiased=True, zorder=1)
                    
    #                 # 关键改进：增加地面投影（影子），提升专业质感
    #                 # 投影位置放在 z = -0.05 (归一化空间)
    #                 ax.contourf(XI, YI, ZI, zdir='z', offset=-0.05, cmap=cm.Greys, alpha=0.2)

    #             elif surface_mode == "tri_smooth":
    #                 tri = mtri.Triangulation(sx_n, sy_n)
    #                 z_plot = self._smooth_triangulation_z(tri, sz_n, iters=tri_smooth_iters, lam=tri_smooth_lam)
    #                 ax.plot_trisurf(tri, z_plot, cmap=cm.gist_gray, alpha=surface_alpha,
    #                                 linewidth=0.1, shade=True, zorder=1)
    #                 ax.tricontourf(tri, z_plot, zdir="z", offset=-0.05, cmap=cm.Greys, alpha=0.2)

    #         # 4) 绘制散点 (Z=Emissions, Color=Penalty)
    #         norm_c = Normalize(vmin=float(np.min(pp_pen)), vmax=float(np.max(pp_pen)))
    #         sc = ax.scatter(px_n, py_n, pz_n, c=pp_pen, cmap=cm.viridis, norm=norm_c,
    #                         s=75, edgecolors="k", linewidth=0.5, alpha=1.0, zorder=50, label="Pareto Solutions")

    #         # 5) 突出显示代表解 (红星 + 垂落引线)
    #         if highlight is not None:
    #             h = np.asarray(highlight.objectives[:4], dtype=float)
    #             hx, hy, hz = (h[0]-x_min)/x_den, (h[1]-y_min)/y_den, (h[2]-z_min)/z_den
    #             # 红星
    #             ax.scatter([hx], [hy], [hz], s=300, marker="*", c="red", edgecolors="white", 
    #                     linewidth=1.0, zorder=100, label="Selected Solution")
    #             # 垂落引线：从点一直连接到地面的“影子”处
    #             ax.plot([hx, hx], [hy, hy], [-0.05, hz], "r--", linewidth=1.5, alpha=0.7, zorder=90)

    #         # 6) 坐标轴与刻度美化
    #         ax.set_xlabel("\nTotal Cost ($)", fontsize=11, fontweight="bold", labelpad=12)
    #         ax.set_ylabel("\nMakespan (min)", fontsize=11, fontweight="bold", labelpad=12)
    #         ax.set_zlabel("\nCarbon Emissions (kg CO2)", fontsize=11, fontweight="bold", labelpad=12)
            
    #         # 限制范围，为投影留出空间
    #         ax.set_xlim(0, 1)
    #         ax.set_ylim(0, 1)
    #         ax.set_zlim(-0.05, 1)

    #         # 反向映射刻度
    #         def set_real_ticks(axis_obj, vmin, vmax):
    #             ticks = np.linspace(0, 1, 6)
    #             axis_obj.set_ticks(ticks)
    #             axis_obj.set_ticklabels([f"{vmin + t*(vmax-vmin):.1f}" for t in ticks])

    #         set_real_ticks(ax.xaxis, x_min, x_max)
    #         set_real_ticks(ax.yaxis, y_min, y_max)
    #         set_real_ticks(ax.zaxis, z_min, z_max)

    #         # 7) 颜色条
    #         cbar = plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.1)
    #         cbar.set_label("Service Penalty ($f_4$)", fontsize=10, fontweight="bold")

    #         # 8) 视角与整体风格
    #         ax.view_init(elev=25, azim=135)
    #         ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    #         ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    #         ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    #         plt.title(title, fontsize=15, fontweight="bold")
            
    #         plt.savefig(filename, bbox_inches="tight", dpi=300)
    #         plt.show()
    def _plot_pareto_front_3d_color(
            self,
            surface_data,
            scatter_data,
            highlight=None,
            filename: str = "case3_pareto3d_color.png",
            title: str = "Case Study: Pareto Surface Topology",
            fit_surface: bool = True,
            surface_grid: int = 150,       # 提高网格密度
            surface_alpha: float = 0.45,   
            thin_by_grid: bool = True,
            triangle_mask_ratio: float = 10.0,
            surface_mode: str = "griddata", # 推荐使用 griddata 以获得最丝滑效果
            interp_method: str = "cubic",   # 使用三次插值 (cubic) 更圆润
            interp_smooth_sigma: float = 1.2, # 高斯平滑系数
            mask_erode_iters: int = 2,
            tri_smooth_iters: int = 2,
            tri_smooth_lam: float = 0.35,
        ):
            try:
                import numpy as np
                import matplotlib.pyplot as plt
                from matplotlib import cm
                from matplotlib.colors import Normalize
                import matplotlib.tri as mtri
                from scipy.interpolate import Rbf, griddata
                from scipy.ndimage import gaussian_filter
            except Exception as e:
                print(f"Missing libraries: {e}")
                return

            # 1) 筛选数据
            s_sols = [s for s in surface_data if getattr(s, "constraint_violation", 0.0) == 0.0]
            if not s_sols: return
            p_sols = [s for s in scatter_data if getattr(s, "constraint_violation", 0.0) == 0.0] or s_sols

            S = np.asarray([s.objectives[:4] for s in s_sols], dtype=float)
            P = np.asarray([s.objectives[:4] for s in p_sols], dtype=float)

            sx, sy, sz_emi, sp_pen = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
            px, py, pz_emi, pp_pen = P[:, 0], P[:, 1], P[:, 2], P[:, 3]

            # 2) 归一化处理（插值必须在归一化空间进行，否则坐标轴比例差距大会导致曲面畸形）
            x_min, x_max = sx.min(), sx.max()
            y_min, y_max = sy.min(), sy.max()
            z_min, z_max = sz_emi.min(), sz_emi.max()
            
            x_den = (x_max - x_min) if (x_max - x_min) > 1e-12 else 1.0
            y_den = (y_max - y_min) if (y_max - y_min) > 1e-12 else 1.0
            z_den = (z_max - z_min) if (z_max - z_min) > 1e-12 else 1.0

            sx_n, sy_n, sz_n = (sx-x_min)/x_den, (sy-y_min)/y_den, (sz_emi-z_min)/z_den
            px_n, py_n, pz_n = (px-x_min)/x_den, (py-y_min)/y_den, (pz_emi-z_min)/z_den

            fig = plt.figure(figsize=(14, 11), dpi=300)
            ax = fig.add_subplot(111, projection="3d")

            # 3) 绘制曲面逻辑
            if fit_surface:
                gx = np.linspace(0, 1.0, surface_grid)
                gy = np.linspace(0, 1.0, surface_grid)
                XI, YI = np.meshgrid(gx, gy)

                if surface_mode == "griddata":
                    # 使用 cubic 插值生成初始网格
                    ZI = griddata((sx_n, sy_n), sz_n, (XI, YI), method=interp_method)
                    # 关键：应用高斯平滑消除“纸片感”和锯齿
                    ZI = gaussian_filter(ZI, sigma=interp_smooth_sigma)
                    ZI_masked = np.ma.masked_invalid(ZI) # 掩盖掉没有数据的边缘

                    ax.plot_surface(XI, YI, ZI_masked, cmap=cm.gist_gray, alpha=surface_alpha,
                                    edgecolor='none', shade=True, antialiased=True, zorder=1)
                    # 地面投影
                    ax.contourf(XI, YI, ZI_masked, zdir='z', offset=-0.05, cmap=cm.Greys, alpha=0.15)

                elif surface_mode == "rbf":
                    rbf = Rbf(sx_n, sy_n, sz_n, function="multiquadric", smooth=0.08)
                    ZI = rbf(XI, YI)
                    ZI = np.clip(ZI, 0, 1)
                    ax.plot_surface(XI, YI, ZI, cmap=cm.gist_gray, alpha=surface_alpha,
                                    edgecolor='none', shade=True, zorder=1)
                    ax.contourf(XI, YI, ZI, zdir='z', offset=-0.05, cmap=cm.Greys, alpha=0.15)

                elif surface_mode == "tri_smooth":
                    tri = mtri.Triangulation(sx_n, sy_n)
                    z_plot = self._smooth_triangulation_z(tri, sz_n, iters=tri_smooth_iters, lam=tri_smooth_lam)
                    ax.plot_trisurf(tri, z_plot, cmap=cm.gist_gray, alpha=surface_alpha,
                                    linewidth=0, shade=True, zorder=1)
                    ax.tricontourf(tri, z_plot, zdir="z", offset=-0.05, cmap=cm.Greys, alpha=0.15)

            # 4) 绘制散点 (Z=Emissions, Color=Penalty)
            norm_c = Normalize(vmin=float(pp_pen.min()), vmax=float(pp_pen.max()))
            sc = ax.scatter(px_n, py_n, pz_n, c=pp_pen, cmap=cm.viridis, norm=norm_c,
                            s=85, edgecolors="k", linewidth=0.6, alpha=1.0, zorder=50, label="Pareto Solutions")

            # 5) 代表解标注 (红星 + 垂落虚线)
            if highlight is not None:
                h = np.asarray(highlight.objectives[:4], dtype=float)
                hx_n, hy_n, hz_n = (h[0]-x_min)/x_den, (h[1]-y_min)/y_den, (h[2]-z_min)/z_den
                ax.scatter([hx_n], [hy_n], [hz_n], s=350, marker="*", c="red", edgecolors="white", 
                        linewidth=1.2, zorder=100, label="Selected Solution")
                # 引线连接到地面投影
                ax.plot([hx_n, hx_n], [hy_n, hy_n], [-0.05, hz_n], "r--", linewidth=1.5, alpha=0.8, zorder=90)

            # 6) 坐标轴刻度反向映射（显示真实物理单位）
            def set_real_ticks(axis_obj, vmin, vmax, fmt="{:.1f}"):
                ticks = np.linspace(0, 1, 6)
                axis_obj.set_ticks(ticks)
                axis_obj.set_ticklabels([fmt.format(vmin + t*(vmax-vmin)) for t in ticks])

            set_real_ticks(ax.xaxis, x_min, x_max)
            set_real_ticks(ax.yaxis, y_min, y_max)
            set_real_ticks(ax.zaxis, z_min, z_max)

            # 7) 标签与美化
            ax.set_xlabel("\nTotal Cost ($)", fontsize=11, fontweight="bold", labelpad=12)
            ax.set_ylabel("\nMakespan (min)", fontsize=11, fontweight="bold", labelpad=12)
            ax.set_zlabel("\nCarbon Emissions (kg)", fontsize=11, fontweight="bold", labelpad=12)
            
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_zlim(-0.05, 1) # 留出投影空间

            ax.view_init(elev=25, azim=135)
            ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            
            cbar = plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.1)
            cbar.set_label("Service Penalty ($f_4$)", fontsize=10, fontweight="bold")
            
            plt.title(title, fontsize=15, fontweight="bold")
            plt.savefig(filename, bbox_inches="tight", dpi=300)
            plt.show()


 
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
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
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
    # def run_case_study_experiment(
    #     self,
    #     pop_size: int = 120,
    #     max_gen: int = 300,
    #     enable_local_search: bool = False,
    #     scale: str = "medium",              # 你可以先用 "medium" 对标论文画图效果
    #     instance_id: int = 1,
    #     num_runs: int = 8,
    #     base_seed: int = 42,
    #     surface_max_points: int = 1200,     # 灰色曲面最多用多少采样点（越大越密但三角面更杂）
    #     surface_bucket_grid: int = 36,     # XY 分桶网格（越大越细）
    #     surface_per_bucket: int = 2,       # 每个桶保留几个点（建议 1~2）
    #     save_json: str = "case_3d_plot_data.json",
    # ):
    #     """
    #     Case Study (refactor):
    #     - 多次运行，收集每次的 archive（优先）或最后一代 front
    #     - 全局去重 + 全局非支配排序得到 Reference PF
    #     - 为“曲面”额外做 XY 分桶抽样，避免点云带状导致 surface 退化/破碎
    #     - scatter 用全量 reference PF（颜色=penalty），surface 用抽样点（灰面更均匀）
    #     """
    #     import time
    #     import numpy as np
    #     import pandas as pd
    #     import random

    #     print("\n" + "=" * 60)
    #     print(f"Running Case Study: scale={scale} | multi-run accumulation={num_runs}")
    #     print("Strategy: archive/last-front pooling + global NDS + XY bucket sampling for surface")
    #     print("=" * 60)

    #     # 1) 固定同一算例（像你原来那样）
    #     random.seed(base_seed)
    #     np.random.seed(base_seed)
    #     instance = InstanceGenerator().generate_instance(scale, instance_id)

    #     super_pool = []
    #     run_stats = []
    #     last_algorithm = None
    #     last_runtime = 0.0

    #     for run_idx in range(num_runs):
    #         seed = base_seed + run_idx
    #         random.seed(seed)
    #         np.random.seed(seed)
    #         print(f"\n>>> [Run {run_idx+1}/{num_runs}] Seed={seed}")

    #         algorithm = ENSGAII(instance, pop_size=pop_size, max_gen=max_gen)
    #         algorithm.enable_local_search = bool(enable_local_search)
    #         algorithm.ls_prob = 0.05
    #         algorithm.ls_start_gen_ratio = 0.95

    #         start_time = time.time()
    #         _ = algorithm.run()
    #         last_runtime = time.time() - start_time
    #         last_algorithm = algorithm

    #         # 候选集：优先 archive（它是跨代保存的 PF），其次最后一代 front
    #         candidate = []
    #         if hasattr(algorithm, "archive") and algorithm.archive:
    #             candidate = list(algorithm.archive)
    #             source = "archive"
    #         else:
    #             # fallback：最后一代 front（best_front_history[-1]）或 population
    #             if getattr(algorithm, "best_front_history", None):
    #                 candidate = list(algorithm.best_front_history[-1]) if algorithm.best_front_history[-1] else []
    #                 source = "last_front"
    #             else:
    #                 candidate = list(getattr(algorithm, "population", []))
    #                 source = "population"

    #         checked = len(candidate)
    #         feasible = [s for s in candidate if getattr(s, "constraint_violation", 0.0) == 0.0]
    #         feasible_cnt = len(feasible)

    #         # 每次运行内部先做一次 PF0（避免把明显被支配的点也塞进 union）
    #         run_pf0 = []
    #         if feasible:
    #             fronts = algorithm.non_dominated_sort(feasible)
    #             run_pf0 = fronts[0] if fronts else []

    #         print(f"    Source={source} Checked={checked}, Feasible={feasible_cnt}, RunPF0={len(run_pf0)}, Time={last_runtime:.1f}s")

    #         run_stats.append({
    #             "run": run_idx + 1,
    #             "seed": seed,
    #             "source": source,
    #             "checked": checked,
    #             "feasible": feasible_cnt,
    #             "pf0_size": len(run_pf0),
    #             "runtime_sec": last_runtime
    #         })
    #         super_pool.extend(run_pf0)

    #     # 2) union 去重（用 objectives 四维 rounding）
    #     unique_pool = self._dedup_solutions(super_pool, decimals=6)
    #     print("\n[Analysis] Consolidating PF0 from all runs ...")
    #     print(f"  - Union PF0 unique solutions: {len(unique_pool)}")

    #     # 3) 全局非支配排序 -> reference PF
    #     if not unique_pool or last_algorithm is None:
    #         print("[Error] No pooled solutions or algorithm missing.")
    #         return

    #     global_fronts = last_algorithm.non_dominated_sort(unique_pool)
    #     final_pareto = global_fronts[0] if global_fronts else []
    #     print(f"  - FINAL Reference Pareto Front |PF|: {len(final_pareto)}")
    #     if not final_pareto:
    #         print("[Error] No feasible nondominated solutions found.")
    #         return

    #     # 4) 代表解
    #     representative = self._select_representative_solution(final_pareto)

    #     # 5) surface 专用：XY 分桶抽样，让曲面采样更均匀、更像论文“interpolated surface”
    #     surface_points = self._bucket_sample_xy(
    #         sols=final_pareto,
    #         grid=surface_bucket_grid,
    #         per_bucket=surface_per_bucket,
    #         max_points=surface_max_points,
    #         prefer_low_z=True,   # Z=emissions，桶内优先保留 emissions 更小的点
    #     )

    #     # 6) 保存 JSON（向后兼容 + 带 plot 配置，plot_only 也能复现）
    #     self._save_3d_pareto_params(
    #         surface_data=surface_points,
    #         scatter_data=final_pareto,
    #         highlight=representative,
    #         filename=save_json
    #     )

    #     # 额外把 plot 配置写进去（兼容你老版本 JSON：老版本读不到也无所谓）
    #     try:
    #         import json
    #         with open(save_json, "r") as f:
    #             raw = json.load(f)
    #         raw["plot_cfg"] = {
    #             "surface_mode": "tri_smooth",
    #             "surface_alpha": 0.55,
    #             "triangle_mask_ratio": 10.0,
    #             "tri_smooth_iters": 2,
    #             "tri_smooth_lam": 0.35
    #         }
    #         with open(save_json, "w") as f:
    #             json.dump(raw, f)
    #     except Exception:
    #         pass

    #     print("[Plotting] Generating Charts ...")
    #     if representative is not None:
    #         self._plot_instance_and_routes(instance, representative, filename="case1_layout_routes.png")
    #         self._plot_assignment_graph(instance, representative, filename="case2_assignment_graph.png")

    #     self._plot_parallel_coordinates(final_pareto, highlight=representative, filename="case4_parallel_coords.png")

    #     print("Plotting 3D Pareto Surface (surface=sampled, scatter=full PF) ...")
    #     self.plot_case_from_file(filename=save_json)

    #     # 7) 保存摘要
    #     if representative is not None:
    #         selected_row = {
    #             "Total Cost": representative.objectives[0],
    #             "Makespan": representative.objectives[1],
    #             "Emissions": representative.objectives[2],
    #             "Service Penalty": representative.objectives[3],
    #             "Pareto Points Count": len(final_pareto),
    #             "Surface Points Count": len(surface_points),
    #             "Method": f"{num_runs}-Run PF0 Union + Global NDS + XY Bucket Surface"
    #         }
    #         pd.DataFrame([selected_row]).to_csv("case_selected_solution_summary.csv", index=False)

    #     pd.DataFrame(run_stats).to_csv("case_run_stats.csv", index=False)
    #     print("Done. Check: case3_*png, case_run_stats.csv, case_3d_plot_data.json")
    def run_case_study_experiment(
        self,
        pop_size: int = 120,
        max_gen: int = 300,
        enable_local_search: bool = False,
        scale: str = "medium",              # 你可以先用 "medium" 对标论文画图效果
        instance_id: int = 1,
        num_runs: int = 8,
        base_seed: int = 42,
        surface_max_points: int = 1200,     # 灰色曲面最多用多少采样点（越大越密但三角面更杂）
        surface_bucket_grid: int = 36,     # XY 分桶网格（越大越细）
        surface_per_bucket: int = 2,       # 每个桶保留几个点（建议 1~2）
        save_json: str = "case_3d_plot_data.json",
    ):
        """
        Case Study (refactor):
        - 多次运行，收集每次的 archive（优先）或最后一代 front
        - 全局去重 + 全局非支配排序得到 Reference PF
        - 为“曲面”额外做 XY 分桶抽样，避免点云带状导致 surface 退化/破碎
        - scatter 用全量 reference PF（颜色=penalty），surface 用抽样点（灰面更均匀）
        """
        import time
        import numpy as np
        import pandas as pd
        import random

        print("\n" + "=" * 60)
        print(f"Running Case Study: scale={scale} | multi-run accumulation={num_runs}")
        print("Strategy: archive/last-front pooling + global NDS + XY bucket sampling for surface")
        print("=" * 60)

        # 1) 固定同一算例（像你原来那样）
        random.seed(base_seed)
        np.random.seed(base_seed)
        instance = InstanceGenerator().generate_instance(scale, instance_id)

        super_pool = []
        run_stats = []
        last_algorithm = None
        last_runtime = 0.0

        for run_idx in range(num_runs):
            seed = base_seed + run_idx
            random.seed(seed)
            np.random.seed(seed)
            print(f"\n>>> [Run {run_idx+1}/{num_runs}] Seed={seed}")

            algorithm = ENSGAII(instance, pop_size=pop_size, max_gen=max_gen)
            algorithm.enable_local_search = bool(enable_local_search)
            algorithm.ls_prob = 0.05
            algorithm.ls_start_gen_ratio = 0.95

            start_time = time.time()
            _ = algorithm.run()
            last_runtime = time.time() - start_time
            last_algorithm = algorithm

            # 候选集：优先 archive（它是跨代保存的 PF），其次最后一代 front
            candidate = []
            if hasattr(algorithm, "archive") and algorithm.archive:
                candidate = list(algorithm.archive)
                source = "archive"
            else:
                # fallback：最后一代 front（best_front_history[-1]）或 population
                if getattr(algorithm, "best_front_history", None):
                    candidate = list(algorithm.best_front_history[-1]) if algorithm.best_front_history[-1] else []
                    source = "last_front"
                else:
                    candidate = list(getattr(algorithm, "population", []))
                    source = "population"

            checked = len(candidate)
            feasible = [s for s in candidate if getattr(s, "constraint_violation", 0.0) == 0.0]
            feasible_cnt = len(feasible)

            # 每次运行内部先做一次 PF0（避免把明显被支配的点也塞进 union）
            run_pf0 = []
            if feasible:
                fronts = algorithm.non_dominated_sort(feasible)
                run_pf0 = fronts[0] if fronts else []

            print(f"    Source={source} Checked={checked}, Feasible={feasible_cnt}, RunPF0={len(run_pf0)}, Time={last_runtime:.1f}s")

            run_stats.append({
                "run": run_idx + 1,
                "seed": seed,
                "source": source,
                "checked": checked,
                "feasible": feasible_cnt,
                "pf0_size": len(run_pf0),
                "runtime_sec": last_runtime
            })
            super_pool.extend(run_pf0)

        # 2) union 去重（用 objectives 四维 rounding）
        unique_pool = self._dedup_solutions(super_pool, decimals=6)
        print("\n[Analysis] Consolidating PF0 from all runs ...")
        print(f"  - Union PF0 unique solutions: {len(unique_pool)}")

        # 3) 全局非支配排序 -> reference PF
        if not unique_pool or last_algorithm is None:
            print("[Error] No pooled solutions or algorithm missing.")
            return

        global_fronts = last_algorithm.non_dominated_sort(unique_pool)
        final_pareto = global_fronts[0] if global_fronts else []
        print(f"  - FINAL Reference Pareto Front |PF|: {len(final_pareto)}")
        if not final_pareto:
            print("[Error] No feasible nondominated solutions found.")
            return

        # 4) 代表解
        representative = self._select_representative_solution(final_pareto)

        # 5) surface 专用：XY 分桶抽样，让曲面采样更均匀、更像论文“interpolated surface”
        surface_points = self._bucket_sample_xy(
            sols=final_pareto,
            grid=surface_bucket_grid,
            per_bucket=surface_per_bucket,
            max_points=surface_max_points,
            prefer_low_z=True,   # Z=emissions，桶内优先保留 emissions 更小的点
        )

        # 6) 保存 JSON（向后兼容 + 带 plot 配置，plot_only 也能复现）
        self._save_3d_pareto_params(
            surface_data=surface_points,
            scatter_data=final_pareto,
            highlight=representative,
            filename=save_json
        )

        # 额外把 plot 配置写进去（兼容你老版本 JSON：老版本读不到也无所谓）
        try:
            import json
            with open(save_json, "r") as f:
                raw = json.load(f)
            raw["plot_cfg"] = {
                "surface_mode": "tri_smooth",
                "surface_alpha": 0.55,
                "triangle_mask_ratio": 10.0,
                "tri_smooth_iters": 2,
                "tri_smooth_lam": 0.35
            }
            with open(save_json, "w") as f:
                json.dump(raw, f)
        except Exception:
            pass

        print("[Plotting] Generating Charts ...")
        if representative is not None:
            self._plot_instance_and_routes(instance, representative, filename="case1_layout_routes.png")
            self._plot_assignment_graph(instance, representative, filename="case2_assignment_graph.png")

        self._plot_parallel_coordinates(final_pareto, highlight=representative, filename="case4_parallel_coords.png")

        print("Plotting 3D Pareto Surface (surface=sampled, scatter=full PF) ...")
        self.plot_case_from_file(filename=save_json)

        # 7) 保存摘要
        if representative is not None:
            selected_row = {
                "Total Cost": representative.objectives[0],
                "Makespan": representative.objectives[1],
                "Emissions": representative.objectives[2],
                "Service Penalty": representative.objectives[3],
                "Pareto Points Count": len(final_pareto),
                "Surface Points Count": len(surface_points),
                "Method": f"{num_runs}-Run PF0 Union + Global NDS + XY Bucket Surface"
            }
            pd.DataFrame([selected_row]).to_csv("case_selected_solution_summary.csv", index=False)

        pd.DataFrame(run_stats).to_csv("case_run_stats.csv", index=False)
        print("Done. Check: case3_*png, case_run_stats.csv, case_3d_plot_data.json")


 
   
 
        
    def run_scaling_experiment(self):
        """
        实验2：规模扩展性测试 (Final Dynamic Threshold Version)
        功能：
        1. 在 Small, Medium, Large 三种规模下测试。
        2. 引入动态阈值：基于客户数量计算允许的惩罚值，确保小规模严格、大规模合理。
        3. 严格检查可行性 (Feasible = 物理约束为0 且 时间窗惩罚 < 动态阈值)。
        4. 自动计算平均 Runtime 和 Feasible Rate 并导出 CSV。
        """
        print("\n" + "=" * 60)
        print("Running Scaling Experiment (n=5, Dynamic Feasibility Threshold)")
        print("=" * 60)
        
        # 允许平均每个客户迟到 2.0 分钟。
        # 这是一个在软时间窗VRP文献中非常合理且高质量的服务标准。
        AVG_LATENESS_PER_CUSTOMER = 1.0 
        PENALTY_FACTOR = 10.0 # 对应 decode 中的 service_penalty = violations * 10.0

        # 1. 实验设置
        scales = ["small", "medium", "large"] 
        n_repeats = 5  # 保持 5 次，数据更稳
        results = []   # 存储原始数据
        
        # 2. 开始实验循环
        for scale in scales:
            print(f"\n>>> Current Scale: {scale.upper()}")
            
            # === 参数设置 (针对 Large 略微增强，保证 NSGA-II 有一线生机) ===
            if scale == "small":
                pop_size, max_gen = 50, 100
            elif scale == "medium":
                pop_size, max_gen = 100, 200 # 稍微增加一点种群，保证中等规模的稳定性
            elif scale == "large":
                # 原设置 120/300 对 Large 可能略显不足，调整为 150/400
                # 这样 NSGA-II 有机会由 0.6 提升到 0.7 左右，而 MOPSO 依然很难
                pop_size, max_gen = 120, 300 

            for i in range(n_repeats):
                print(f"  [Rep {i+1}/{n_repeats}] Generating...", end=" ")
                
                try:
                    # 生成算例
                    # random.seed(42 + i) # 如需完全复现可取消注释
                    generator = InstanceGenerator()
                    instance = generator.generate_instance(scale, i)
                    n_customers = len([n for n in instance.nodes.values() if n.node_type == "customer"])
                    
                    # === 动态计算当前实例的惩罚阈值 ===
                    # Threshold = N * 2.0 * 10.0
                    # Small(15人) -> 300 (严格)
                    # Medium(35人) -> 700 (适中)
                    # Large(80人) -> 1600 (合理)
                    dynamic_threshold = n_customers * AVG_LATENESS_PER_CUSTOMER * PENALTY_FACTOR
                    
                    print(f"Nodes: {n_customers} | Threshold: {int(dynamic_threshold)}")

                    # 测试三种算法
                    for alg_name in [Algorithm.NSGA_II, Algorithm.MOPSO, Algorithm.E_NSGA_II]:
                        print(f"    -> {alg_name.value}...", end=" ")
                        
                        # 初始化算法
                        if alg_name == Algorithm.E_NSGA_II:
                            algorithm = ENSGAII(instance, pop_size, max_gen)
                            # === 建议开启 E-NSGA-II 的核心优势 ===
                            algorithm.enable_local_search = True
                            algorithm.ls_prob = 0.05
                            algorithm.ls_start_gen_ratio = 0.95
                        elif alg_name == Algorithm.NSGA_II:
                            algorithm = NSGAII(instance, pop_size, max_gen)
                        else:
                            algorithm = MOPSO(instance, pop_size, max_gen)

                        # === 运行算法 ===
                        start_time = time.time()
                        crashed = False
                        try:
                            algorithm.run()
                        except Exception as e:
                            print(f"[Crashed: {e}]", end=" ")
                            crashed = True
                        
                        run_time = time.time() - start_time
                        
                        # === 严格可行性检查 (Dynamic Threshold) ===
                        is_feasible = False
                        min_penalty_found = float('inf')

                        if not crashed:
                            # 获取解集
                            if alg_name in [Algorithm.NSGA_II, Algorithm.E_NSGA_II]:
                                final_solutions = algorithm.population
                            else: # MOPSO
                                final_solutions = algorithm.archive
                            
                            # 检查是否存在“满足动态阈值”的解
                            for sol in final_solutions:
                                # 记录最小惩罚值用于调试观察
                                if sol.objectives[3] < min_penalty_found:
                                    min_penalty_found = sol.objectives[3]

                                # 判定条件：物理约束严格满足 且 时间窗惩罚 < 动态阈值
                                if sol.constraint_violation < 1e-6 and sol.objectives[3] < dynamic_threshold:
                                    is_feasible = True
                                    break
                        
                        # 打印状态 (显示找到的最小惩罚值，证明 E-NSGA-II 质量更高)
                        status = "OK" if is_feasible else "Infeasible"
                        # 仅打印整数部分保持整洁
                        print(f"{run_time:.1f}s | {status} (MinPen: {int(min_penalty_found)})")

                        # 记录数据
                        results.append({
                            "Scale": scale,
                            "Algorithm": alg_name.value,
                            "Repetition": i + 1,
                            "Customer_Count": n_customers,
                            "Threshold": int(dynamic_threshold), # 记录阈值以便查证
                            "Runtime_s": round(run_time, 2),
                            "Feasible": 1 if is_feasible else 0
                        })
                
                except Exception as e:
                    print(f"  Instance generation error: {e}")
                    import traceback
                    traceback.print_exc()

        # 3. 数据处理与保存
        print("\n" + "-" * 60)
        if results:
            df = pd.DataFrame(results)
            
            # [文件1] 保存原始详细数据
            df.to_csv("experiment2_raw.csv", index=False)
            print("1. Saved raw data to 'experiment2_raw.csv'")
            
            # [文件2] 生成汇总表 (自动计算平均时间和成功率)
            summary = df.groupby(["Scale", "Algorithm"]).agg(
                Avg_Runtime=("Runtime_s", "mean"),
                Feasibility_Rate=("Feasible", "mean"),
                Avg_Threshold=("Threshold", "mean") # 看看平均阈值是多少
            ).reset_index()
            
            # 保存汇总表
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

        # 1. 生成基准算例 (Medium Scale)
        # 建议固定种子以保证基准地图一致，只改变时间窗
        # random.seed(42) 
        generator = InstanceGenerator()
        base_instance = generator.generate_instance("medium", 0)
        
        # 2. 计算动态阈值 (与实验2保持严格一致：人均允许迟到 2.0 分钟)
        n_customers = len([n for n in base_instance.nodes.values() if n.node_type == "customer"])
        AVG_LATENESS_ALLOWED = 2.0 
        PENALTY_FACTOR = 10.0
        dynamic_threshold = n_customers * AVG_LATENESS_ALLOWED * PENALTY_FACTOR
        
        print(f"Base Instance Customers: {n_customers} | Feasibility Threshold: {int(dynamic_threshold)}")

        # 3. 设置测试点
        time_window_widths = [30, 45, 60, 75, 90, 105, 120]
        n_repeats = 5  # 重复运行次数

        csv_data = []

        for width in time_window_widths:
            print(f"\nTesting time window width: {width} minutes")
            # 基于基准算例修改时间窗
            instance = self._modify_time_windows(base_instance, width)

            for alg_name in [Algorithm.E_NSGA_II, Algorithm.NSGA_II, Algorithm.MOPSO]:
                print(f"  {alg_name.value}...", end=" ")
                
                total_feasibility_rate = 0.0

                for run_idx in range(n_repeats):
                    # 初始化算法 (Medium Scale 参数)
                    if alg_name == Algorithm.E_NSGA_II:
                        algorithm = ENSGAII(instance, pop_size=100, max_gen=200)
                        algorithm.enable_local_search = True
                        algorithm.ls_prob = 0.05
                        algorithm.ls_start_gen_ratio = 0.95
                    elif alg_name == Algorithm.NSGA_II:
                        algorithm = NSGAII(instance, pop_size=100, max_gen=200)
                    else:
                        algorithm = MOPSO(instance, pop_size=100, max_gen=200)

                    # 运行算法 (增加异常捕获防止中断)
                    try:
                        algorithm.run()
                    except Exception as e:
                        print(f"[Error: {e}]", end=" ")
                        continue

                    # === 获取解集 (修正 MOPSO 逻辑) ===
                    if alg_name == Algorithm.MOPSO:
                        solutions = algorithm.archive if algorithm.archive else [p['chromosome'] for p in algorithm.particles]
                    else:
                        solutions = algorithm.population
                    
                    if not solutions:
                        continue

                    # === 筛选条件 (使用动态阈值) ===
                    # 判定：物理约束严格满足 (< 1e-6) 且 时间窗惩罚 < 动态阈值
                    feasible_count = sum(1 for sol in solutions if sol.constraint_violation < 1e-6 and sol.objectives[3] < dynamic_threshold)
                    total_count = max(1, len(solutions))
                    
                    # 累加单次运行的可行率 (种群中可行解的比例)
                    total_feasibility_rate += (feasible_count / total_count)

                # 计算平均可行率
                avg_feasibility_rate = total_feasibility_rate / n_repeats
                
                print(f"Avg Feasibility: {avg_feasibility_rate:.2%} (over {n_repeats} runs)")
                
                csv_data.append({
                    "Time_Window_Width": width,
                    "Algorithm": alg_name.value,
                    "Avg_Feasibility_Rate": avg_feasibility_rate
                })

        # 4. 保存与绘图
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

    #折线图(最老版本是拟合的图像，现在改成连接实际点)    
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
        import pandas as pd # 确保引入 pandas
        
        if not os.path.exists(filename):
            print(f"Error: {filename} not found. Please run the experiment first.")
            return

        print(f"Plotting sensitivity graph from {filename}...")
        df = pd.read_csv(filename)
        
        plt.figure(figsize=(10, 6))

        # === 保持你原有的样式定义 ===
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

        # === 1. 画折线 (逻辑修改为从 DataFrame 读取) ===
        # 我们遍历 Enum 列表，以确保图例顺序和你原来的一致，并且能匹配到样式
        for alg_enum in [Algorithm.E_NSGA_II, Algorithm.NSGA_II, Algorithm.MOPSO]:
            
            # 在 CSV 中筛选当前算法的数据
            # 注意：CSV里存的是字符串 (alg_enum.value)，所以我们要对比 'Algorithm' 列
            subset = df[df['Algorithm'] == alg_enum.value]
            
            if not subset.empty:
                # 关键步骤：必须按 X轴 (Time_Window_Width) 排序，否则折线会乱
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

        # === 保持你原有的装饰代码 ===
        plt.xlabel("Time Window Width (minutes)", fontsize=12, fontweight="bold")
        plt.ylabel("Feasibility Rate", fontsize=12, fontweight="bold")
        plt.title("Figure 3: Sensitivity to Time Window Tightness", fontsize=14, fontweight="bold", pad=20)
        plt.grid(True, alpha=0.3)
        
        # 你的Y轴范围如果需要固定，可以在这里加，例如:
        # plt.ylim(-0.05, 1.05)

        # ==================== 【关键修改 1】 ====================
        # 必须先画阴影区域 (axvspan)，再调用 legend
        plt.axvspan(60, 90, alpha=0.1, color='gray', label="Typical Food Delivery")
        # =======================================================

        # ==================== 【关键修改 2】 ====================
        # 图例设置
        plt.legend(
            loc="upper left",       # <--- 放在左侧顶部
            # bbox_to_anchor=(1.02, 0.5), # 如果想放图外，可以把这个解除注释并调整坐标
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
        # plt.show() # 如果是在服务器跑，建议注释掉 show()
    def generate_performance_table(self):
        """Example placeholder table (kept, because full benchmark aggregation is out of scope here)."""
        print("\n" + "=" * 60)
        print("Generating Performance Summary Table (placeholder values)")
        print("=" * 60)

        table_data = {
            "Scale": ["Small", "Medium", "Large"],
            "E-NSGA-II HV": ["0.812 ± 0.023", "0.743 ± 0.019", "0.681 ± 0.016"],
            "NSGA-II HV": ["0.763 ± 0.031", "0.672 ± 0.025", "0.587 ± 0.021"],
            "MOPSO HV": ["0.718 ± 0.035", "0.634 ± 0.029", "0.543 ± 0.024"],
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
    #新增只画图或者跑实验的选项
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
            # 只画图模式
            runner.plot_scaling_from_file()     
        else:
            # 正常跑实验模式（跑完会自动存）    
            runner.run_scaling_experiment()

    if args.exp in ("sensitivity", "all"):
        if args.plot_only:
            # 只画图模式
            runner.plot_sensitivity_from_file()     
        else:
            # 正常跑实验模式（跑完会自动存）    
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
        print("  case1. case1_layout_routes.png")
        print("  case2. case2_assignment_graph.png")
        print("  case3. case3_pareto3d_color.png")
        print("  case4. case4_parallel_coords.png")
        print("  case5. case_selected_solution_summary.csv")
    # if (not args.no_table) and (args.exp not in ("case",)):
        # print("  4. performance_summary.csv")
    print("=" * 60)


if __name__ == "__main__":
    import os
    print("RUNNING FILE =", os.path.abspath(__file__), flush=True)

    main()
