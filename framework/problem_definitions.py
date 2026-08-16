# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Problem Definitions for ATLAS
==============================

Defines the supported NP-hard combinatorial optimization benchmarks:
FSS (Flow Shop Scheduling), CVRP, CVRPTW, and QAP.
Provides ProblemConfig and PROBLEM_REGISTRY for problem-specific configuration.
"""

from typing import Dict, List, Optional


# ============================================================================
# PROBLEM CONFIGURATION
# ============================================================================

class ProblemConfig:
    """Configuration for a specific optimization problem"""
    
    def __init__(
        self,
        name: str,
        function_name: str,
        input_params: Dict[str, str],
        output_description: str,
        specific_requirements: List[str],
        problem_description: str,
        constraints: Optional[List[str]] = None,
        example: Optional[str] = None,
        allow_randomness: bool = True,
        task_description: Optional[str] = None,
        approach_guidance: Optional[str] = None
    ):
        """
        Args:
            name: Human-readable problem name
            function_name: Name of the function to implement
            input_params: Dictionary of parameter names to descriptions
            output_description: Description of expected output format
            specific_requirements: List of technical requirements
            problem_description: Detailed problem description
            constraints: Optional list of problem constraints
            example: Optional concrete example to illustrate the problem
            allow_randomness: Whether randomness is appropriate for this problem
            task_description: Task framing (e.g., "Your task is to design an algorithm...")
            approach_guidance: Guidance on what approaches are allowed (e.g., "You may use any algorithmic approach...")
        """
        self.name = name
        self.function_name = function_name
        self.input_params = input_params  # Dict: {param_name: description}
        self.output_description = output_description
        self.specific_requirements = specific_requirements
        self.problem_description = problem_description
        self.constraints = constraints or []
        self.example = example  # Optional example to illustrate the problem
        self.allow_randomness = allow_randomness  # Whether randomness is appropriate for this problem
        
        # Prompt-specific fields with sensible defaults
        self.task_description = task_description or "Your task is to design an algorithm to solve the following problem:"
        self.approach_guidance = approach_guidance or "You may use any algorithmic approach you choose: classical algorithms, heuristics, meta-heuristics, hybrid, or novel methods you devise."
    
    def get_input_description(self) -> str:
        """Format input parameters as readable description"""
        if len(self.input_params) == 1:
            return list(self.input_params.values())[0]
        else:
            return ", ".join([f"{name}: {desc}" for name, desc in self.input_params.items()])
    
    def get_function_signature(self) -> str:
        """Generate function signature"""
        params = ", ".join(self.input_params.keys())
        return f"def {self.function_name}({params}):"


# ============================================================================
# PROBLEM REGISTRY
# ============================================================================

# Problem registry - extensible for new problems
PROBLEM_REGISTRY = {

    "FSS": ProblemConfig(
        name="Flow Shop Scheduling",
        function_name="solve_fssp",
        input_params={
            "n_jobs": "int, number of jobs to schedule",
            "n_machines": "int, number of machines in the sequence",
            "processing_times": "2D numpy array of shape (n_jobs, n_machines) where processing_times[i][j] gives the time for job i on machine j"
        },
        output_description="list of int, a permutation of job indices [0, 1, ..., n_jobs-1] representing the order jobs are processed through all machines",
        specific_requirements=[
            "Return a permutation: a list containing each job index (0 to n_jobs-1) exactly once",
            "The returned sequence determines job order on ALL machines (if job i comes before job j in your sequence, then i is processed before j on every machine)",
            "OBJECTIVE: Minimize the makespan (the total time from start until the last job completes its last operation)"
        ],
        problem_description="""Flow Shop Scheduling: You manage a factory where all products (jobs) must flow through machines in the same fixed sequence. While different jobs take different times on each machine, they all visit Machine 0 first, then Machine 1, and so on. The challenge is scheduling these jobs to minimize the total completion time (makespan) by exploiting parallel processing opportunities - while one job uses a downstream machine, another can start on an earlier machine.
This is a permutation flow shop problem: the order you choose applies to ALL machines. If Job A goes before Job B on Machine 0, then Job A also goes before Job B on Machine 1, Machine 2, and so on.""",
    constraints=[
        "Each job must visit machines in strict order: Machine 0 -> Machine 1 -> Machine 2 -> ... -> Machine (n_machines-1)",
        "Machine capacity: Each machine processes at most one operation at a time",
        "Non-preemption: Operations cannot be interrupted once started",
        "Precedence: Job j's operation on machine k+1 cannot start until its operation on machine k completes",
        "Blocking: If machine k is occupied by another job, job j must wait"
    ],
    example="""Example with 2 jobs on 3 machines (all jobs follow Machine 0 -> Machine 1 -> Machine 2):
  Job 0: [10, 5, 8]  ->  10 time units on Machine 0, then 5 on Machine 1, then 8 on Machine 2
  Job 1: [ 3,12, 6]  ->   3 time units on Machine 0, then 12 on Machine 1, then 6 on Machine 2

If you return the sequence [0, 1]:
  - Job 0 starts at time 0: Machine 0 [0-10], Machine 1 [10-15], Machine 2 [15-23] -> finishes at 23
  - Job 1 starts after Job 0 on Machine 0: Machine 0 [10-13], Machine 1 [15-27], Machine 2 [27-33] -> finishes at 33
  - Makespan = 33

If you return the sequence [1, 0]:
  - Job 1 starts at time 0: Machine 0 [0-3], Machine 1 [3-15], Machine 2 [15-21] -> finishes at 21
  - Job 0 starts after Job 1 on Machine 0: Machine 0 [3-13], Machine 1 [15-20], Machine 2 [21-29] -> finishes at 29
  - Makespan = 29 (better!)

Parallel processing insight: Sequence [1, 0] is better because Job 1's short Machine 0 time (3 units) allows Job 0 to start Machine 0 quickly, then they can overlap on different machines.""",
        allow_randomness=True
    ),
    
    "CVRP": ProblemConfig(
        name="Capacitated Vehicle Routing Problem",
        function_name="solve_cvrp",
        input_params={
            "depot_coords": "tuple of float, (x, y) coordinates of the depot",
            "customer_coords": "list of tuples, coordinates of customers indexed 0 to n-1, e.g., [(x_0, y_0), (x_1, y_1), (x_2, y_2), ...]",
            "customer_demands": "list of int, demands for customers indexed 0 to n-1, e.g., [demand_0, demand_1, demand_2, ...]",
            "vehicle_capacity": "int, maximum capacity per vehicle"
        },
        output_description="list of routes, where each route is a list of customer indices (0 to n-1) representing the order customers are visited by that vehicle",
        specific_requirements=[
            "Return a list of routes: [[route0], [route1], ...] where each route is a list of customer indices",
            "Example: [[0, 3], [1, 2]] means route 0 visits customers 0 then 3, route 1 visits customers 1 then 2",
            "Customer indices range from 0 to n-1 (e.g., if 50 customers, valid indices are 0 to 49)",
            "Do NOT include the depot in routes - it is implicit that all routes start and end at the depot",
            "Distance is calculated as Euclidean distance between coordinates",
            "You can use as many vehicles as needed (unlimited fleet)"
        ],
        problem_description="""Capacitated Vehicle Routing Problem: You manage a fleet of delivery vehicles that must serve all customers from a central depot. 
        Each vehicle has a limited capacity, and each customer has a specific demand. 
        All vehicles start at the depot, visit their assigned customers, and return to the depot. 
        The challenge is to design efficient routes that serve all customers while respecting vehicle capacity constraints and minimizing the total distance 
        traveled by all vehicles combined.""",
        constraints=[
            "Each customer index (0 to n-1) must appear in exactly one route",
            "Total demand in any route must not exceed vehicle_capacity.",
            "All vehicles start and end at the depot"
        ],
        example="""Depot at (0, 0), 4 customers, capacity = 15, unlimited vehicles
        
        Depot: (0, 0)
        Customer 0: (2, 3), demand = 7
        Customer 1: (5, 1), demand = 5
        Customer 2: (1, 4), demand = 8
        Customer 3: (4, 2), demand = 3

        INVALID solution: [[0, 1, 2]]
        
        Route 0: depot -> customer 0 -> customer 1 -> customer 2 -> depot
            - Demand: 7 + 5 + 8 = 20 > 15 (INVALID! Exceeds capacity)
            - Customer 3 is missing (INVALID! Not all customers served)
        This solution violates constraints and will be rejected.

        Poor solution (3 routes): [[0], [1, 3], [2]]
        
        Route 0: depot -> customer 0 -> depot
            - Demand: 7 <= 15 (OK)
            - Distance: depot->0: sqrt(2^2+3^2) = 3.6, 0->depot: 3.6
            - Total: 7.2
        
        Route 1: depot -> customer 1 -> customer 3 -> depot
            - Demand: 5 + 3 = 8 <= 15 (OK)
            - Distance: depot->1: sqrt(5^2+1^2) = 5.1, 1->3: sqrt((4-5)^2+(2-1)^2) = 1.4, 3->depot: sqrt(4^2+2^2) = 4.5
            - Total: 11.0
        
        Route 2: depot -> customer 2 -> depot
            - Demand: 8 <= 15 (OK)
            - Distance: depot->2: sqrt(1^2+4^2) = 4.1, 2->depot: 4.1
            - Total: 8.2
        
        Total distance = 7.2 + 11.0 + 8.2 = 26.4

        Better solution (2 routes): [[0, 3], [2, 1]]
        
        Route 0: depot -> customer 0 -> customer 3 -> depot
            - Demand: 7 + 3 = 10 <= 15 (OK)
            - Distance: depot->0: 3.6, 0->3: sqrt((4-2)^2+(2-3)^2) = 2.2, 3->depot: 4.5
            - Total: 10.3
        
        Route 1: depot -> customer 2 -> customer 1 -> depot
            - Demand: 8 + 5 = 13 <= 15 (OK)
            - Distance: depot->2: 4.1, 2->1: sqrt((5-1)^2+(1-4)^2) = 5.0, 1->depot: 5.1
            - Total: 14.2
        
        Total distance = 10.3 + 14.2 = 24.5 (better!)

        Key insight: Combining customers into fewer routes can reduce total distance if customers are geographically close and demands allow it. 
        Customer 0 and 3 are nearby, as are customers 2 and 1.""",
        allow_randomness=True
    ),
    "CVRPTW": ProblemConfig(
        name="Capacitated Vehicle Routing Problem with Time Windows",
        function_name="solve_cvrptw",
        input_params={
            "depot_coords": "tuple of float, (x, y) coordinates of the depot",
            "depot_time_window": "tuple of float, (opening_time, closing_time) for the depot time window",
            "customer_coords": "list of tuples, coordinates of customers indexed 0 to n-1, e.g., [(x_0, y_0), (x_1, y_1), (x_2, y_2), ..., (x_n-1, y_n-1)]",
            "customer_demands": "list of int, demands for customers indexed 0 to n-1, e.g., [demand_0, demand_1, demand_2, ..., demand_n-1]",
            "customer_service_times": "numpy array of floats, service times for customers indexed 0 to n-1, e.g., [time_0, time_1, ..., time_n-1]",
            "customer_time_windows": "2D numpy array of shape (n, 2), time windows for customers indexed 0 to n-1, e.g., [[tw_start_0, tw_end_0], [tw_start_1, tw_end_1], ..., [tw_start_n-1, tw_end_n-1]]",
            "capacity": "int, maximum capacity per vehicle"
        },
        output_description="list of routes, where each route is a list of customer indices (0 to n-1) representing the order customers are visited by that vehicle",
        specific_requirements=[
            "Return a list of routes: [[route0], [route1], ...] where each route is a list of customer indices",
            "Example: [[0, 3], [1, 2]] means route 0 visits customers 0 then 3, route 1 visits customers 1 then 2",
            "Customer indices range from 0 to n-1 (e.g., if 50 customers, valid indices are 0 to 49)",
            "Do NOT include the depot in routes - it is implicit that all routes start and end at the depot",
            "Depot has zero service time",
            "Distance equals time (Euclidean distance between coordinates)",
            "You can use as many vehicles as needed (unlimited fleet)",
            "Time window constraint applies to SERVICE START time, not raw arrival time or completion time",
            "Time windows are INCLUSIVE [tw_start, tw_end]. Arriving exactly at tw_start or tw_end is acceptable.",
            "Service can extend beyond tw_end as long as arrival and service start occurred within the window"
        ],
        problem_description="""Capacitated Vehicle Routing Problem with Time Windows: You manage a fleet of delivery vehicles serving customers from a central depot.
        Each vehicle has limited capacity, and each customer has a specific demand and a time window [tw_start, tw_end] for when service can begin.
        Vehicles travel between locations (distance = travel time), may wait if arriving before the time window opens, perform service, then continue.
        The depot also has operating hours [opening, closing]. All routes must start and end at the depot within its time window.
        You must satisfy three types of hard constraints: customer coverage (visit each exactly once), vehicle capacity (total demand per route),
        and time windows (service start times for customers and return times for the depot). The objective is to minimize total distance traveled by all vehicles.""",
        constraints=[
            "Each customer index (0 to n-1) must appear in exactly one route",
            "Total demand in any route must not exceed capacity",
            "All vehicles start and end at the depot",
            "For each customer, service start time must satisfy: tw_start <= service_start_time <= tw_end",
            "If arrival_time < tw_start, the vehicle waits until tw_start, then begins service (feasible)",
            "If service_start_time > tw_end, the route is infeasible (constraint violation)",
            "Vehicles must return to depot within the depot's time window"
        ],
        example="""Given input parameters (2 customers, capacity = 15):

        depot_coords = (0, 0)
        depot_time_window = (0.0, 2.5)
        customer_coords = [(0.3, 0.4), (0.6, 0.8)]
        customer_demands = [7, 8]
        customer_service_times = [0.3, 0.4]
        customer_time_windows = [[0.6, 0.8], [1.0, 1.5]]

        EXAMPLE 1 - Depot time window violation: [[0, 1]]

        Route: depot -> customer 0 -> customer 1 -> depot
            - Demand: 7 + 8 = 15 <= 15 (capacity OK)
            - Start at depot at time 0.0
            - Travel to customer 0: distance = sqrt(0.3^2 + 0.4^2) = 0.5, arrive at 0.5
            - Customer 0 window [0.6, 0.8]: arrive 0.5 < 0.6, wait until 0.6, service 0.6 to 0.9
            - Travel to customer 1: distance = sqrt((0.6-0.3)^2 + (0.8-0.4)^2) = 0.5, arrive at 0.9 + 0.5 = 1.4
            - Customer 1 window [1.0, 1.5]: arrive 1.4, service 1.4 to 1.8 (OK for customer 1)
            - Return to depot: distance = sqrt(0.6^2 + 0.8^2) = 1.0, arrive at 1.8 + 1.0 = 2.8
            - Depot window [0.0, 2.5]: arrive 2.8 > 2.5 (DEPOT TIME WINDOW VIOLATED!)
        Invalid: Capacity satisfied, all customer time windows satisfied, but vehicle returns to depot at 2.8 after depot closes at 2.5.

        EXAMPLE 2 - Customer time window violation: [[1, 0]]

        Route: depot -> customer 1 -> customer 0 -> depot
            - Demand: 8 + 7 = 15 <= 15 (capacity OK)
            - Start at depot at time 0.0
            - Travel to customer 1: distance = 1.0, arrive at 1.0
            - Customer 1 window [1.0, 1.5]: arrive 1.0 (OK - arriving exactly at tw_start is valid)
            - Service 1.0 to 1.4
            - Travel to customer 0: distance = 0.5, arrive at 1.4 + 0.5 = 1.9
            - Customer 0 window [0.6, 0.8]: arrive 1.9 > 0.8 (CUSTOMER TIME WINDOW VIOLATED!)
        Invalid: Customer 0's tw_end (0.8) is exceeded because service would begin at 1.9.

        VALID solution: [[0], [1]] (separate routes)

        Route 0: depot -> customer 0 -> depot
            - Demand: 7 <= 15 (capacity OK)
            - Travel to customer 0: 0.5, wait until 0.6, service 0.6 to 0.9
            - Return to depot: 0.5, arrive at 0.9 + 0.5 = 1.4 <= 2.5 (depot OK)

        Route 1: depot -> customer 1 -> depot
            - Demand: 8 <= 15 (capacity OK)
            - Travel to customer 1: 1.0, arrive at 1.0 (exactly at tw_start - valid)
            - Service 1.0 to 1.4
            - Return to depot: 1.0, arrive at 1.4 + 1.0 = 2.4 <= 2.5 (depot OK)

        Note: Time windows are INCLUSIVE [tw_start, tw_end]. Arriving exactly at tw_start or tw_end is acceptable.
        For example, if depot closes at 2.5, arriving at exactly 2.5 is valid, but 2.50001 would be invalid.

        Key insight: This problem has two independent constraint types that both limit route construction. CAPACITY constraints
        limit which customers can be combined (total demand cannot exceed vehicle capacity). TIME WINDOW constraints limit the
        order and timing (must begin service at each customer within its time window AND return to depot before it closes).
        Combining customers may violate either constraint type, requiring separate routes. Each route must satisfy: (1) total
        demand within capacity, (2) begin service at each customer within its time window, (3) return to depot within the depot's
        time window. The challenge is finding routes that minimize distance while satisfying both capacity and temporal
        constraints simultaneously.""",
        allow_randomness=True
    ),
    "QAP": ProblemConfig(
        name="Quadratic Assignment Problem",
        function_name="solve_qap",
        input_params={
            "flow_matrix": "2D numpy array of shape (n, n) representing flow between facilities 0 to n-1. This matrix is symmetric with zero diagonal: flow[i][j] = flow[j][i] and flow[i][i] = 0",
            "distance_matrix": "2D numpy array of shape (n, n) representing distances between locations 0 to n-1. This matrix is symmetric with zero diagonal: distance[i][j] = distance[j][i] and distance[i][i] = 0"
        },
        output_description="list of int, a permutation of facility indices (0 to n-1) representing the assignment of facilities to locations where assignment[i] gives the location assigned to facility i. Both facility indices (i) and location values range from 0 to n-1.",
        specific_requirements=[
            "Return a permutation of indices 0 to n-1",
            "assignment[i] = j means facility i is assigned to location j",
            "The number of facilities equals the number of locations (n facilities, n locations)",
            "OBJECTIVE: Minimize the total cost = sum over all pairs (i,k) of flow[i][k] * distance[assignment[i]][assignment[k]] (for example, if assignment[0] = 2, this means facility 0 is assigned to location 2)"
        ],
        problem_description="""Quadratic Assignment Problem: You need to assign n facilities to n locations. 
        There is a flow of materials between each pair of facilities, and a distance between each pair of locations. 
        The cost of assigning facility i to location p and facility k to location q is flow[i][k] * distance[p][q]. 
        The challenge is finding the assignment that minimizes the total cost across all facility pairs, which depends 
        quadratically on the assignment (hence 'Quadratic' Assignment Problem).""",
        constraints=[
            "The assignment must be a permutation of indices 0 to n-1 (each facility assigned to exactly one location, each location gets exactly one facility)"
        ],
        example="""Example with 3 facilities (indices 0,1,2) and 3 locations (indices 0,1,2):

        Flow matrix (how much flows between facilities):
          [[0, 5, 8],
           [5, 0, 3],
           [8, 3, 0]]
        
        Distance matrix (distances between locations):
          [[0, 2, 4],
           [2, 0, 3],
           [4, 3, 0]]
        
        VALID EXAMPLES:
        
        VALID Assignment [0, 1, 2] (identity assignment: each facility at its same-numbered location):
        - Facility 0 at location 0, Facility 1 at location 1, Facility 2 at location 2
        - Cost calculation (sum over all pairs):
          - flow[0][1] * dist[0][1] = 5 * 2 = 10
          - flow[0][2] * dist[0][2] = 8 * 4 = 32
          - flow[1][0] * dist[1][0] = 5 * 2 = 10
          - flow[1][2] * dist[1][2] = 3 * 3 = 9
          - flow[2][0] * dist[2][0] = 8 * 4 = 32
          - flow[2][1] * dist[2][1] = 3 * 3 = 9
        - Total cost = 10 + 32 + 10 + 9 + 32 + 9 = 102
        
        VALID Assignment [1, 0, 2] (swap first two):
        - Facility 0 at location 1, Facility 1 at location 0, Facility 2 at location 2
        - Cost calculation:
          - flow[0][1] * dist[1][0] = 5 * 2 = 10
          - flow[0][2] * dist[1][2] = 8 * 3 = 24
          - flow[1][0] * dist[0][1] = 5 * 2 = 10
          - flow[1][2] * dist[0][2] = 3 * 4 = 12
          - flow[2][0] * dist[2][1] = 8 * 3 = 24
          - flow[2][1] * dist[2][0] = 3 * 4 = 12
        - Total cost = 10 + 24 + 10 + 12 + 24 + 12 = 92 (better!)
        
        Key insight: Facilities with high flow between them should be placed at locations with low distance. 
        The quadratic nature means the cost depends on BOTH the flow pattern and the distance pattern.
        
        INVALID EXAMPLES (constraint violations):
        
        INVALID Assignment [1, 1, 2] (duplicate location):
        - Facility 0 at location 1, Facility 1 at location 1, Facility 2 at location 2
        - VIOLATION: Location 1 assigned twice (to facilities 0 and 1), and location 0 is not assigned
        
        INVALID Assignment [0, 1, 3] (out of range):
        - Facility 0 at location 0, Facility 1 at location 1, Facility 2 at location 3
        - VIOLATION: Location 3 does not exist (valid locations are 0, 1, 2)
        
        INVALID Assignment [0, 1] (wrong length):
        - Only 2 facilities assigned out of 3
        - VIOLATION: Assignment length mismatch (must assign all n facilities) """,
        allow_randomness=True
    ),
    # Placeholder for future problems 
}
