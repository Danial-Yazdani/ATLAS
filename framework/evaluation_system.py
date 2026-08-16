# Author: Danial Yazdani <danial.yazdani@gmail.com>
# Copyright (c) 2026 Danial Yazdani

"""
Evaluation System for ATLAS
============================

Persistent evaluator infrastructure for executing and benchmarking LLM-generated
algorithms across multiple problem instances, with parallel worker support.
"""

import os
# Prevent fork-deadlock: ensure BLAS/OMP threads are limited in workers too
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import gc
import hashlib
import json
import time
import traceback
import signal
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, TimeoutError, wait, FIRST_COMPLETED
from typing import Dict, Any, Optional
import threading
import numpy as np
import random
import itertools
import math
import collections
import heapq
import copy
from dotenv import load_dotenv, find_dotenv

from framework.validation_protocol import derive_execution_seed


# ============================================================================
# USER-CODE OUTPUT SILENCER
# ============================================================================
import contextlib as _contextlib
import io as _io
import sys as _sys


# Best-effort handle to libc for flushing C-level stdio buffers (FILE*).
# If unavailable (e.g., unusual platforms), we silently skip libc flushing —
# the Python-level + fd-level redirects still fully suppress normal output.
try:
    import ctypes as _ctypes
    _LIBC = _ctypes.CDLL(None)
except Exception:
    _LIBC = None


def _flush_libc_stdio():
    """Best-effort: flush libc's stdio buffers (fflush(NULL))."""
    if _LIBC is None:
        return
    try:
        _LIBC.fflush(None)
    except Exception:
        pass


@_contextlib.contextmanager
def _silence_user_code_output():
    """Suppress all stdout/stderr emitted by user-supplied (LLM-generated) code.

    Redirects at TWO levels so nothing escapes to the parent terminal:
      1. ``sys.stdout`` / ``sys.stderr`` are swapped to in-memory buffers,
         which catches Python ``print(...)`` calls.
      2. The underlying file descriptors 1 and 2 are duplicated to
         ``/dev/null``, which catches anything written via
         ``sys.__stdout__``, ``os.write(1, ...)``, or C-extension code that
         bypasses Python-level stdout.

    Hardening:
      * Real stdout/stderr are flushed BEFORE swap, so any pending framework
        output reaches the terminal first and is not captured into the
        in-memory buffer.
      * libc stdio buffers are flushed BOTH before swap (push pre-existing
        framework output to fd 1/2) and before restore (drop user-code's
        pending C-level writes into /dev/null instead of the terminal).
      * All restoration runs in ``finally`` and is wrapped in try/except so a
        partial failure cannot leave the worker with broken streams.

    The framework's own logging is unaffected: this context manager is only
    wrapped around ``exec(user_code)`` and the user-defined solver call inside
    the per-instance worker functions. On exit, both levels are fully restored
    so subsequent framework prints still reach the terminal.
    """
    # Flush the real streams BEFORE swapping so framework output that was
    # written just prior to entering the silencer is visible to the user
    # rather than getting captured (and discarded) by our StringIO buffers.
    try:
        _sys.stdout.flush()
    except Exception:
        pass
    try:
        _sys.stderr.flush()
    except Exception:
        pass
    _flush_libc_stdio()

    old_stdout = _sys.stdout
    old_stderr = _sys.stderr
    _sys.stdout = _io.StringIO()
    _sys.stderr = _io.StringIO()

    devnull_fd = None
    saved_stdout_fd = None
    saved_stderr_fd = None
    try:
        try:
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            saved_stdout_fd = os.dup(1)
            saved_stderr_fd = os.dup(2)
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)
        except OSError:
            # If FD-level redirection is unavailable, fall back to the
            # Python-level redirect already in place above.
            pass
        yield
    finally:
        # Drop any user-code Python output captured into the buffers.
        try:
            _sys.stdout.flush()
        except Exception:
            pass
        try:
            _sys.stderr.flush()
        except Exception:
            pass
        # Flush libc's stdio buffers WHILE fd 1/2 still point at /dev/null,
        # so any C-level pending output is discarded instead of leaking to
        # the terminal after we restore the real fds.
        _flush_libc_stdio()

        # Restore OS-level fds first.
        try:
            if saved_stdout_fd is not None:
                os.dup2(saved_stdout_fd, 1)
                os.close(saved_stdout_fd)
        except OSError:
            pass
        try:
            if saved_stderr_fd is not None:
                os.dup2(saved_stderr_fd, 2)
                os.close(saved_stderr_fd)
        except OSError:
            pass
        try:
            if devnull_fd is not None:
                os.close(devnull_fd)
        except OSError:
            pass

        # Restore Python-level streams unconditionally.
        _sys.stdout = old_stdout
        _sys.stderr = old_stderr


# ============================================================================
# FSS (Flow Shop Scheduling) CLASSES AND UTILITIES
# ============================================================================

class FSSInstance:
    """Represents a single Flow Shop Scheduling instance."""
    
    def __init__(self, processing_times: np.ndarray, n_jobs: int, n_machines: int):
        """
        Args:
            processing_times: Shape (n_jobs, n_machines) - processing_times[job][machine]
            n_jobs: Number of jobs
            n_machines: Number of machines
        """
        self.processing_times = processing_times
        self.n_jobs = n_jobs
        self.n_machines = n_machines


def validate_and_calculate_fssp_makespan(job_sequence, processing_times, n_jobs, n_machines):
    """
    Validate FSS job sequence and calculate makespan.
    
    This function:
    1. Validates the job sequence is a valid permutation
    2. Simulates the schedule following all FSS constraints
    3. Calculates and returns the actual makespan
    
    Args:
        job_sequence: List/array of job indices representing processing order
        processing_times: numpy array of shape (n_jobs, n_machines)
        n_jobs: Number of jobs
        n_machines: Number of machines
        
    Returns:
        float: The calculated makespan
        
    Raises:
        ValueError: If the sequence is invalid or violates constraints
    """
    # Convert to numpy array and ensure it's the right type
    try:
        job_sequence = np.asarray(job_sequence, dtype=int)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Job sequence must be convertible to integer array: {e}")
    
    # Validation 1: Check length
    if len(job_sequence) != n_jobs:
        raise ValueError(f"Job sequence length {len(job_sequence)} != n_jobs {n_jobs}")
    
    # Validation 2: Check it's a valid permutation (contains exactly 0 to n_jobs-1)
    if not np.array_equal(np.sort(job_sequence), np.arange(n_jobs)):
        missing = set(range(n_jobs)) - set(job_sequence)
        duplicated = [j for j in job_sequence if np.sum(job_sequence == j) > 1]
        if missing:
            raise ValueError(f"Job sequence is missing jobs: {sorted(missing)}")
        if duplicated:
            raise ValueError(f"Job sequence has duplicate jobs: {sorted(set(duplicated))}")
        raise ValueError(f"Job sequence {job_sequence.tolist()} is not a valid permutation of 0 to {n_jobs-1}")
    
    # Now simulate the schedule following FSS constraints
    # Track completion time for each job (when it finishes its last operation)
    job_completion_time = np.zeros(n_jobs)
    
    # Track when each machine becomes available
    machine_available_time = np.zeros(n_machines)
    
    # Process jobs in the given sequence
    for job in job_sequence:
        # Each job must process through all machines in order: 0, 1, 2, ..., n_machines-1
        for machine in range(n_machines):
            processing_time = processing_times[job][machine]
            
            # Constraint: Job must wait for previous operation to complete
            # (if machine > 0, job must have finished on machine-1 first)
            if machine == 0:
                job_ready_time = 0  # First machine, job can start anytime
            else:
                job_ready_time = job_completion_time[job]  # Must finish previous machine first
            
            # Constraint: Machine must be available (not processing another job)
            machine_ready_time = machine_available_time[machine]
            
            # Start time is when BOTH job and machine are ready
            start_time = max(job_ready_time, machine_ready_time)
            end_time = start_time + processing_time
            
            # Update times
            job_completion_time[job] = end_time  # Job's completion time updated
            machine_available_time[machine] = end_time  # Machine now available at end_time
    
    # Makespan is when the last job finishes
    makespan = float(np.max(job_completion_time))
    
    return makespan


# ============================================================================
# CVRP (Capacitated Vehicle Routing Problem) Support
# ============================================================================

class CVRPInstance:
    """Represents a single CVRP instance."""
    
    def __init__(self, coordinates: np.ndarray, demands: np.ndarray, capacity: int):
        """
        Args:
            coordinates: Shape (n_customers+1, 2) - [depot, customer1, customer2, ...]
                        Depot is at index 0, customers at indices 1 to n
            demands: Shape (n_customers+1,) - demands[0]=0 (depot), demands[1:] are customer demands
            capacity: Vehicle capacity
        """
        self.coordinates = coordinates
        self.demands = demands
        self.capacity = capacity
        self.n_customers = len(demands) - 1  # Exclude depot
        
        # Precompute distance matrix for efficiency
        self.distance_matrix = np.linalg.norm(
            coordinates[:, np.newaxis] - coordinates, axis=2
        )
    
    def calculate_route_distance(self, route):
        """
        Calculate total distance for a single route.
        
        Args:
            route: List of node indices (can include or exclude depot)
        
        Returns:
            float: Total distance (depot -> customers -> depot)
        """
        # Add depot at start and end if not present
        full_route = [0]  # Start at depot
        for node in route:
            if node != 0:  # Skip depot in middle
                full_route.append(node)
        full_route.append(0)  # Return to depot
        
        # Calculate distance
        total_distance = 0.0
        for i in range(len(full_route) - 1):
            total_distance += self.distance_matrix[full_route[i], full_route[i+1]]
        
        return total_distance
    
    def calculate_route_demand(self, route):
        """Calculate total demand for a route."""
        return sum(self.demands[node] for node in route if node != 0)


# ============================================================================
# CVRPTW (Capacitated Vehicle Routing Problem with Time Windows) Support
# ============================================================================

class CVRPTWInstance:
    """Represents a single CVRPTW instance with time window constraints."""
    
    def __init__(self, depot_coords: tuple, customer_coords: list, demands: list, 
                 capacity: int, service_times: np.ndarray, time_windows: np.ndarray, 
                 max_time: float = 4.6):
        """
        Args:
            depot_coords: (x, y) coordinates of the depot
            customer_coords: List of (x, y) tuples for customers indexed 0 to n-1
            demands: List of customer demands for customers 0 to n-1 (n elements, depot NOT included)
            capacity: Vehicle capacity
            service_times: Service time at each location [depot, customer_0, ..., customer_n-1] (n+1 elements with depot at index 0)
            time_windows: Array of shape (n+1, 2) with [early_time, late_time] for [depot, customer_0, ..., customer_n-1] (depot at index 0)
            max_time: Maximum time horizon
        """
        self.depot_coords = depot_coords
        self.customer_coords = customer_coords
        self.demands = demands
        self.capacity = capacity
        self.service_times = service_times
        self.time_windows = time_windows
        self.max_time = max_time
        
        # Pre-compute distance matrix
        all_coords = [depot_coords] + customer_coords
        self.distance_matrix = np.linalg.norm(
            np.array(all_coords)[:, np.newaxis] - np.array(all_coords), 
            axis=2
        )


# ============================================================================
# QAP (Quadratic Assignment Problem) Support
# ============================================================================

class QAPInstance:
    """Represents a single QAP instance."""
    
    def __init__(self, flow_matrix: np.ndarray, distance_matrix: np.ndarray, n_facilities: int):
        """
        Args:
            flow_matrix: Shape (n_facilities, n_facilities) - flow[i][j] is flow between facilities i and j
            distance_matrix: Shape (n_facilities, n_facilities) - distance[p][q] is distance between locations p and q
            n_facilities: Number of facilities (and locations)
        """
        self.flow_matrix = flow_matrix
        self.distance_matrix = distance_matrix
        self.n_facilities = n_facilities

def validate_and_calculate_cvrp_cost(routes, demands, distance_matrix, capacity):
    """
    Validate CVRP solution and calculate total cost.
    
    Args:
        routes: List of routes from LLM, where each route is a list of 0-based customer indices
                Example: [[0, 2, 5], [1, 3, 4]] means route 1 visits customers 0,2,5 and route 2 visits 1,3,4
        demands: Array of demands where index 0 = depot (0), indices 1 to n = customers 0 to n-1
                 Example: demands[0]=0 (depot), demands[1]=demand of customer 0, demands[2]=demand of customer 1, etc.
        distance_matrix: Precomputed distance matrix where index 0 = depot, indices 1 to n = customers 0 to n-1
        capacity: Vehicle capacity constraint
        
    Returns:
        tuple: (total_distance, is_valid, error_message)
        
    Note:
        LLM uses 0-based customer indexing (customers 0 to n-1).
        Internal arrays use depot at index 0, then customers at indices 1 to n.
        So customer_i from LLM maps to demands[i+1] and distance_matrix[i+1].
    """
    n_customers = len(demands) - 1  # Exclude depot
    
    # Track which customers have been visited
    visited = set()
    total_distance = 0.0
    
    for route_idx, route in enumerate(routes):
        # Note: LLM uses 0-based customer indexing (customer 0 to n-1)
        # But our internal arrays use: depot=0, customers=1 to n
        # So we DON'T filter out zeros - customer 0 is valid!
        # Only filter if LLM mistakenly includes depot indices beyond the customer range
        
        cleaned_route = []
        for node in route:
            # Accept customer indices 0 to n-1 (these map to internal indices 1 to n)
            if isinstance(node, (int, float)):
                node_int = int(node)
                if 0 <= node_int < n_customers:
                    cleaned_route.append(node_int)
                # Skip any out-of-range values (could be depot if LLM used internal indexing)
        
        if not cleaned_route:
            continue  # Empty route, skip
        
        # Check for duplicate visits within this route
        if len(cleaned_route) != len(set(cleaned_route)):
            return None, False, f"Route {route_idx} has duplicate customer visits"
        
        # Check if customers already visited in another route
        for node in cleaned_route:
            if node in visited:
                return None, False, f"Customer {node} visited multiple times across routes"
            if node < 0 or node >= n_customers:
                return None, False, f"Invalid customer index {node} (must be 0 to {n_customers-1})"
            visited.add(node)
        
        # Check capacity constraint
        # LLM uses 0-based indexing: customer 0, 1, 2, ..., n-1
        # Internal demands array: demands[0]=depot, demands[1]=customer_0, demands[2]=customer_1, etc.
        # So customer_i from LLM maps to demands[i+1]
        route_demand = sum(demands[node + 1] for node in cleaned_route)
        if route_demand > capacity:
            return None, False, f"Route {route_idx} exceeds capacity: {route_demand} > {capacity}"
        
        # Calculate route distance (depot -> customers -> depot)
        # LLM uses 0-based indexing: customer 0, 1, 2, ..., n-1
        # Internal distance_matrix: index 0=depot, index 1=customer_0, index 2=customer_1, etc.
        # So customer_i from LLM maps to distance_matrix[i+1]
        full_route_dm = [0] + [node + 1 for node in cleaned_route] + [0]
        for i in range(len(full_route_dm) - 1):
            total_distance += distance_matrix[full_route_dm[i], full_route_dm[i+1]]
    
    # Check if all customers visited
    if len(visited) != n_customers:
        missing = set(range(0, n_customers)) - visited
        return None, False, f"Not all customers visited. Missing: {sorted(list(missing))[:10]}"
    
    return total_distance, True, None


def validate_and_calculate_cvrptw_cost(routes, demands, distance_matrix, capacity, 
                                        service_times, time_windows):
    """
    Validate CVRPTW solution and calculate total cost.
    
    Checks:
    - All customers visited exactly once
    - Route capacity constraints
    - Time window constraints (arrival within [early, late])
    - Service time compliance
    
    Args:
        routes: List of routes, each route is a list of customer indices (0 to n-1)
        demands: List/array of demands (depot=0, customers 1 to n)
        distance_matrix: 2D numpy array with travel distances
        capacity: Vehicle capacity
        service_times: Array of service times [depot, customer_0, ..., customer_n-1]
        time_windows: Array of shape (n+1, 2) with [early, late] for each location
    
    Returns:
        tuple: (total_distance, is_valid, error_msg, violations_dict)
        violations_dict contains detailed violation information for repair operator:
            - 'capacity_violations': List of (route_idx, total_demand, capacity)
            - 'time_window_violations': List of (route_idx, customer, arrival, early, late)
            - 'missing_customers': Set of customer indices not visited
            - 'duplicate_customers': Set of customer indices visited multiple times
    """
    violations = {
        'capacity_violations': [],
        'time_window_violations': [],
        'missing_customers': set(),
        'duplicate_customers': set()
    }
    
    n_customers = len(demands) - 1  # Exclude depot
    visited = set()
    total_distance = 0.0
    
    for route_idx, route in enumerate(routes):
        if not route:
            continue
        
        # Clean route: convert to integers, ensure valid indices
        cleaned_route = []
        for node in route:
            if isinstance(node, (int, float)):
                node_int = int(node)
                if 0 <= node_int < n_customers:
                    cleaned_route.append(node_int)
        
        if not cleaned_route:
            continue
        
        # Check for duplicates within this route
        route_set = set(cleaned_route)
        if len(cleaned_route) != len(route_set):
            duplicates = [node for node in route_set if cleaned_route.count(node) > 1]
            violations['duplicate_customers'].update(duplicates)
        
        # Track visited customers across all routes
        for node in cleaned_route:
            if node in visited:
                violations['duplicate_customers'].add(node)
            visited.add(node)
        
        # Validate capacity
        route_demand = sum(demands[node + 1] for node in cleaned_route)  # +1 because demands has depot at index 0
        if route_demand > capacity:
            violations['capacity_violations'].append((route_idx, route_demand, capacity))
        
        # Validate time windows and calculate distance
        current_node = 0  # Start at depot
        current_time = 0.0
        
        for next_node in cleaned_route:
            next_node_in_matrix = next_node + 1  # +1 because matrix has depot at index 0
            
            # Travel to next node
            travel_time = distance_matrix[current_node][next_node_in_matrix]
            current_time += travel_time
            total_distance += travel_time
            
            # Arrival time
            arrival_time = current_time
            early_time = time_windows[next_node_in_matrix][0]
            late_time = time_windows[next_node_in_matrix][1]
            
            # Wait if arrived too early
            if arrival_time < early_time:
                current_time = early_time
            
            # Check if violated late time window
            if arrival_time > late_time:
                violations['time_window_violations'].append(
                    (route_idx, next_node, arrival_time, early_time, late_time)
                )
            
            # Add service time
            current_time += service_times[next_node_in_matrix]
            current_node = next_node_in_matrix
        
        # Return to depot
        travel_time = distance_matrix[current_node][0]
        current_time += travel_time
        total_distance += travel_time
        
        # Check if can return to depot within time window
        if current_time > time_windows[0][1]:
            violations['time_window_violations'].append(
                (route_idx, 'depot_return', current_time, time_windows[0][0], time_windows[0][1])
            )
    
    # Check for missing customers
    all_customers = set(range(n_customers))
    violations['missing_customers'] = all_customers - visited
    
    # Determine validity
    is_valid = (
        len(violations['capacity_violations']) == 0 and
        len(violations['time_window_violations']) == 0 and
        len(violations['missing_customers']) == 0 and
        len(violations['duplicate_customers']) == 0
    )
    
    # Build error message
    if not is_valid:
        errors = []
        if violations['missing_customers']:
            errors.append(f"Missing customers: {sorted(list(violations['missing_customers']))[:10]}")
        if violations['duplicate_customers']:
            errors.append(f"Duplicate visits: {sorted(list(violations['duplicate_customers']))[:10]}")
        if violations['capacity_violations']:
            errors.append(f"Capacity violations: {len(violations['capacity_violations'])} routes")
        if violations['time_window_violations']:
            errors.append(f"Time window violations: {len(violations['time_window_violations'])} occurrences")
        error_msg = "; ".join(errors)
    else:
        error_msg = None
    
    return total_distance, is_valid, error_msg, violations


def validate_and_calculate_qap_cost(assignment, flow_matrix, distance_matrix, n_facilities):
    """
    Validate QAP assignment and calculate cost.
    
    Args:
        assignment: List/array representing facility-to-location assignment
                   assignment[i] = j means facility i is assigned to location j
        flow_matrix: 2D numpy array of shape (n_facilities, n_facilities)
        distance_matrix: 2D numpy array of shape (n_facilities, n_facilities)
        n_facilities: Number of facilities
    
    Returns:
        Tuple[float, bool, Optional[str]]: (cost, is_valid, error_message)
            - cost: Total quadratic assignment cost (or None if invalid)
            - is_valid: True if assignment is valid, False otherwise
            - error_message: Description of constraint violation (or None if valid)
    """
    # Convert to numpy array
    try:
        assignment = np.asarray(assignment, dtype=int)
    except (ValueError, TypeError) as e:
        return None, False, f"Assignment must be convertible to integer array: {e}"
    
    # Validation 1: Check length
    if len(assignment) != n_facilities:
        return None, False, f"Assignment length {len(assignment)} != n_facilities {n_facilities}"
    
    # Validation 2: Check it's a valid permutation (contains exactly 0 to n_facilities-1)
    if not np.array_equal(np.sort(assignment), np.arange(n_facilities)):
        missing = set(range(n_facilities)) - set(assignment)
        duplicated = [j for j in assignment if np.sum(assignment == j) > 1]
        if missing:
            return None, False, f"Assignment is missing locations: {sorted(missing)}"
        if duplicated:
            return None, False, f"Assignment has duplicate locations: {sorted(set(duplicated))}"
        return None, False, f"Assignment {assignment.tolist()} is not a valid permutation of 0 to {n_facilities-1}"
    
    # Calculate quadratic assignment cost (VECTORIZED)
    # Cost = sum over all pairs (i,j) of flow[i][j] * distance[assignment[i]][assignment[j]]
    # Vectorized: permute distance matrix rows and columns, then element-wise multiply with flow
    permuted_distance = distance_matrix[np.ix_(assignment, assignment)]
    total_cost = np.sum(flow_matrix * permuted_distance)
    
    return float(total_cost), True, None


def _canonical_instance_data(problem_type: str, instance: Any) -> Dict[str, Any]:
    """Return a JSON-stable representation used only for split fingerprints."""

    if problem_type == "FSS":
        return {
            "problem_type": problem_type,
            "n_jobs": int(instance.n_jobs),
            "n_machines": int(instance.n_machines),
            "processing_times": np.asarray(
                instance.processing_times, dtype=np.float64
            ).tolist(),
        }
    if problem_type == "CVRP":
        return {
            "problem_type": problem_type,
            "coordinates": np.asarray(
                instance.coordinates, dtype=np.float64
            ).tolist(),
            "demands": np.asarray(instance.demands, dtype=np.int64).tolist(),
            "capacity": int(instance.capacity),
        }
    if problem_type == "CVRPTW":
        return {
            "problem_type": problem_type,
            "depot_coords": np.asarray(
                instance.depot_coords, dtype=np.float64
            ).tolist(),
            "customer_coords": np.asarray(
                instance.customer_coords, dtype=np.float64
            ).tolist(),
            "demands": np.asarray(instance.demands, dtype=np.int64).tolist(),
            "capacity": int(instance.capacity),
            "service_times": np.asarray(
                instance.service_times, dtype=np.float64
            ).tolist(),
            "time_windows": np.asarray(
                instance.time_windows, dtype=np.float64
            ).tolist(),
            "max_time": float(instance.max_time),
        }
    if problem_type == "QAP":
        return {
            "problem_type": problem_type,
            "n_facilities": int(instance.n_facilities),
            "flow_matrix": np.asarray(
                instance.flow_matrix, dtype=np.float64
            ).tolist(),
            "distance_matrix": np.asarray(
                instance.distance_matrix, dtype=np.float64
            ).tolist(),
        }
    raise ValueError(f"Unknown problem_type: {problem_type}")


def _instance_sha256(problem_type: str, instance: Any) -> str:
    payload = json.dumps(
        _canonical_instance_data(problem_type, instance),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha256(payload: Any) -> str:
    """Return a stable SHA-256 digest for a JSON-compatible payload."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _neh_fss_reference(processing_times: np.ndarray) -> float:
    """Return the deterministic NEH heuristic makespan for one FSS instance."""

    processing_times = np.asarray(processing_times, dtype=np.float64)
    n_jobs, n_machines = processing_times.shape
    ordered_jobs = sorted(
        range(n_jobs),
        key=lambda job: (-float(np.sum(processing_times[job])), int(job)),
    )
    sequence = []
    for job in ordered_jobs:
        sequence_length = len(sequence)
        # Forward and backward dynamic programs make every insertion position
        # O(m), so the full NEH construction remains inexpensive for V=100.
        forward = np.zeros((sequence_length + 1, n_machines), dtype=np.float64)
        for position, scheduled_job in enumerate(sequence):
            for machine in range(n_machines):
                previous_machine = forward[position + 1, machine - 1] if machine else 0.0
                forward[position + 1, machine] = max(
                    forward[position, machine], previous_machine
                ) + processing_times[scheduled_job, machine]

        backward = np.zeros((sequence_length + 1, n_machines), dtype=np.float64)
        for position in range(sequence_length - 1, -1, -1):
            scheduled_job = sequence[position]
            for machine in range(n_machines - 1, -1, -1):
                next_machine = backward[position, machine + 1] if machine + 1 < n_machines else 0.0
                backward[position, machine] = max(
                    backward[position + 1, machine], next_machine
                ) + processing_times[scheduled_job, machine]

        alternatives = []
        for position in range(sequence_length + 1):
            candidate = sequence[:position] + [job] + sequence[position:]
            inserted_completion = np.zeros(n_machines, dtype=np.float64)
            for machine in range(n_machines):
                previous_machine = inserted_completion[machine - 1] if machine else 0.0
                inserted_completion[machine] = max(
                    forward[position, machine], previous_machine
                ) + processing_times[job, machine]
            makespan = float(np.max(
                inserted_completion + backward[position]
            ))
            alternatives.append((float(makespan), position, tuple(candidate)))
        sequence = list(min(alternatives)[2])
    return float(validate_and_calculate_fssp_makespan(
        sequence, processing_times, n_jobs, n_machines
    ))


def _clarke_wright_cvrp_reference(instance: CVRPInstance) -> float:
    """Deterministic parallel Clarke-Wright savings reference for CVRP."""

    n_customers = int(instance.n_customers)
    routes = {index: [index] for index in range(n_customers)}
    route_of = {index: index for index in range(n_customers)}
    route_demands = {
        index: float(instance.demands[index + 1])
        for index in range(n_customers)
    }
    distances = instance.distance_matrix
    savings = []
    for left in range(n_customers):
        for right in range(left + 1, n_customers):
            saving = (
                float(distances[0, left + 1])
                + float(distances[0, right + 1])
                - float(distances[left + 1, right + 1])
            )
            savings.append((-saving, left, right))
    savings.sort()

    for negative_saving, left, right in savings:
        if -negative_saving <= 0.0:
            break
        left_route_id = route_of[left]
        right_route_id = route_of[right]
        if left_route_id == right_route_id:
            continue
        left_route = routes[left_route_id]
        right_route = routes[right_route_id]
        if left not in (left_route[0], left_route[-1]):
            continue
        if right not in (right_route[0], right_route[-1]):
            continue
        combined_demand = (
            route_demands[left_route_id] + route_demands[right_route_id]
        )
        if combined_demand > float(instance.capacity):
            continue

        if left_route[-1] != left:
            left_route = list(reversed(left_route))
        if right_route[0] != right:
            right_route = list(reversed(right_route))
        merged = left_route + right_route
        routes[left_route_id] = merged
        route_demands[left_route_id] = combined_demand
        del routes[right_route_id]
        del route_demands[right_route_id]
        for customer in merged:
            route_of[customer] = left_route_id

    ordered_routes = [routes[key] for key in sorted(routes)]
    objective, valid, error = validate_and_calculate_cvrp_cost(
        ordered_routes,
        instance.demands,
        instance.distance_matrix,
        instance.capacity,
    )
    if not valid:
        raise RuntimeError(f"Clarke-Wright CVRP reference is infeasible: {error}")
    return float(objective)


def _cvrptw_route_distance(route, distance_matrix) -> float:
    nodes = [0] + [int(customer) + 1 for customer in route] + [0]
    return float(sum(
        distance_matrix[nodes[index], nodes[index + 1]]
        for index in range(len(nodes) - 1)
    ))


def _cvrptw_route_is_feasible(route, instance: CVRPTWInstance) -> bool:
    demand = sum(float(instance.demands[customer]) for customer in route)
    if demand > float(instance.capacity):
        return False
    current_node = 0
    current_time = 0.0
    for customer in route:
        next_node = int(customer) + 1
        arrival = current_time + float(
            instance.distance_matrix[current_node, next_node]
        )
        early, late = instance.time_windows[next_node]
        if arrival > float(late) + 1e-12:
            return False
        current_time = max(arrival, float(early)) + float(
            instance.service_times[next_node]
        )
        current_node = next_node
    return (
        current_time + float(instance.distance_matrix[current_node, 0])
        <= float(instance.time_windows[0, 1]) + 1e-12
    )


def _cheapest_insertion_cvrptw_reference(instance: CVRPTWInstance) -> float:
    """Deterministic feasible earliest-due-date/cheapest-insertion reference."""

    unassigned = set(range(len(instance.demands)))
    routes = []
    while unassigned:
        feasible_seeds = [
            customer for customer in unassigned
            if _cvrptw_route_is_feasible([customer], instance)
        ]
        if not feasible_seeds:
            raise RuntimeError(
                "Built-in CVRPTW reference found no feasible singleton seed"
            )
        seed = min(
            feasible_seeds,
            key=lambda customer: (
                float(instance.time_windows[customer + 1, 1]),
                customer,
            ),
        )
        route = [seed]
        unassigned.remove(seed)

        while unassigned:
            current_distance = _cvrptw_route_distance(
                route, instance.distance_matrix
            )
            choices = []
            for customer in sorted(unassigned):
                for position in range(len(route) + 1):
                    candidate = route[:position] + [customer] + route[position:]
                    if not _cvrptw_route_is_feasible(candidate, instance):
                        continue
                    added_distance = (
                        _cvrptw_route_distance(
                            candidate, instance.distance_matrix
                        ) - current_distance
                    )
                    choices.append((
                        float(added_distance),
                        customer,
                        position,
                        candidate,
                    ))
            if not choices:
                break
            _added, customer, _position, route = min(choices)
            unassigned.remove(customer)
        routes.append(route)

    demands = np.asarray([0] + list(instance.demands), dtype=np.int64)
    objective, valid, error, _violations = validate_and_calculate_cvrptw_cost(
        routes,
        demands,
        instance.distance_matrix,
        instance.capacity,
        instance.service_times,
        instance.time_windows,
    )
    if not valid:
        raise RuntimeError(
            f"Cheapest-insertion CVRPTW reference is infeasible: {error}"
        )
    return float(objective)


def _greedy_local_search_qap_reference(instance: QAPInstance) -> float:
    """Deterministic greedy assignment plus at most n improving pair swaps."""

    flow = np.asarray(instance.flow_matrix, dtype=np.float64)
    distance = np.asarray(instance.distance_matrix, dtype=np.float64)
    n = int(instance.n_facilities)
    # Total flow u_i = sum_j (f_ij + f_ji) and total distance
    # v_p = sum_q (d_pq + d_qp), exactly as stated in the paper protocol.
    # ATLAS's generated matrices are symmetric, where these equal twice the
    # row sums and induce the identical ordering and identical ties.
    total_flow = flow.sum(axis=1) + flow.sum(axis=0)
    total_distance = distance.sum(axis=1) + distance.sum(axis=0)
    facility_order = sorted(
        range(n),
        key=lambda facility: (-float(total_flow[facility]), facility),
    )
    location_order = sorted(
        range(n),
        key=lambda location: (float(total_distance[location]), location),
    )
    assignment = np.empty(n, dtype=int)
    for facility, location in zip(facility_order, location_order):
        assignment[facility] = location

    # The generated QAP matrices are symmetric with zero diagonals. For that
    # case this vectorized delta matrix is exact and evaluates every pair in
    # one O(n^3) array operation per accepted swap.
    flow_difference = flow[:, np.newaxis, :] - flow[np.newaxis, :, :]
    included = np.ones((n, n, n), dtype=bool)
    for facility in range(n):
        included[facility, :, facility] = False
        included[:, facility, facility] = False
    upper_triangle = np.triu(np.ones((n, n), dtype=bool), k=1)
    for _ in range(n):
        assigned_distance = distance[np.ix_(assignment, assignment)]
        distance_difference = (
            assigned_distance[np.newaxis, :, :]
            - assigned_distance[:, np.newaxis, :]
        )
        delta_matrix = 2.0 * np.sum(
            np.where(included, flow_difference * distance_difference, 0.0),
            axis=2,
        )
        delta_matrix = np.where(upper_triangle, delta_matrix, np.inf)
        flat_index = int(np.argmin(delta_matrix))
        best_delta = float(delta_matrix.flat[flat_index])
        if best_delta >= -1e-12:
            break
        left, right = np.unravel_index(flat_index, delta_matrix.shape)
        assignment[left], assignment[right] = (
            assignment[right], assignment[left]
        )

    objective, valid, error = validate_and_calculate_qap_cost(
        assignment,
        flow,
        distance,
        n,
    )
    if not valid:
        raise RuntimeError(f"Greedy-local-search QAP reference is infeasible: {error}")
    return float(objective)


def _deterministic_reference_objective(problem_type: str, instance: Any) -> float:
    """Compute a candidate-independent, deterministic feasible reference value."""

    if problem_type == "FSS":
        return _neh_fss_reference(instance.processing_times)

    if problem_type == "CVRP":
        return _clarke_wright_cvrp_reference(instance)

    if problem_type == "CVRPTW":
        return _cheapest_insertion_cvrptw_reference(instance)

    if problem_type == "QAP":
        return _greedy_local_search_qap_reference(instance)

    raise ValueError(f"Unknown problem_type: {problem_type}")

# ============================================================================
# MEMORY LIMIT HELPERS (Linux/WSL)
# ============================================================================

def _get_current_vmsize_bytes() -> int:
    """Read the current virtual memory size (VmSize) of this process from /proc.
    
    Returns:
        Virtual memory size in bytes, or 0 if it cannot be read.
    """
    try:
        with open(f'/proc/{os.getpid()}/status') as f:
            for line in f:
                if line.startswith('VmSize:'):
                    # VmSize is reported in kB
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _apply_memory_limit_in_child(memory_limit_mb: int):
    """Apply memory limit from within the child process using resource.setrlimit.
    
    Called as a ProcessPoolExecutor initializer.  Uses RLIMIT_AS to cap the
    virtual address space of the worker.  When the worker tries to allocate
    beyond this limit, Python raises MemoryError which is caught by the
    evaluation framework and triggers the repair operator.
    
    IMPORTANT: With fork-based multiprocessing, child processes inherit the
    reference's full virtual address space (VmSize), which can be very large
    (~6 GB+ when torch/CUDA/transformers are loaded).  Setting RLIMIT_AS to
    just the desired limit would fail immediately because the inherited virtual
    space already exceeds it.  Instead, we read the child's current VmSize
    and set RLIMIT_AS = current_vmsize + memory_limit_mb so only NEW
    allocations by the worker are capped.
    
    Only sets the *soft* limit so the original hard limit is preserved.
    
    Args:
        memory_limit_mb: Maximum NEW memory in megabytes the worker may
                         allocate beyond its inherited footprint (0 = no limit)
    """
    if memory_limit_mb <= 0:
        return
    try:
        import resource
        current_vmsize = _get_current_vmsize_bytes()
        memory_limit_bytes = memory_limit_mb * 1024 * 1024
        effective_limit = current_vmsize + memory_limit_bytes
        _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (effective_limit, hard))
    except Exception as e:
        raise RuntimeError(
            f"Failed to apply the required {memory_limit_mb}MB additional "
            f"address-space allowance in child {os.getpid()}: {e}"
        ) from e


# ============================================================================
# EVALUATION WORKER FUNCTIONS
# ============================================================================


def _seed_candidate_execution(execution_seed: int) -> None:
    """Reset candidate-visible RNGs to a stable common-random-number seed."""

    seed = int(execution_seed) & 0xFFFFFFFF
    random.seed(seed)
    np.random.seed(seed)


def _classify_failure(error: Any, traceback_text: Optional[str] = None,
                      *, is_memory_limit: bool = False,
                      scope: Optional[str] = None) -> str:
    """Map evaluator errors to a compact, machine-readable failure category."""

    text = f"{error or ''}\n{traceback_text or ''}".lower()
    if is_memory_limit or "memoryerror" in text or "memory limit" in text:
        return "memory_limit"
    if "timeout" in text or "deadline" in text or "made no progress" in text:
        return "timeout"
    if scope in {"instance_collection", "evaluation_watchdog"}:
        return "collection_error"
    if scope == "instance_generation":
        return "generation_error"
    if any(token in text for token in (
        "constraint violation", "invalid solution", "invalid job sequence",
        "not all customers", "missing customers", "duplicate", "exceeds capacity",
        "time window violation", "not a valid permutation",
    )):
        return "constraint_violation"
    if any(token in text for token in (
        "function 'solve_", "no callable", "expected list", "must return",
        "invalid customer index", "code execution failed",
    )):
        return "invalid_output"
    return "execution_error"

def _evaluate_single_fss_instance(args):
    """Evaluate one FSS instance with timeout enforcement - designed for ProcessPoolExecutor"""
    (code_str, processing_times, n_jobs, n_machines, instance_idx, timeout,
     execution_seed) = args
    
    import threading
    import queue
    
    # Container for result and error
    result_queue = queue.Queue()
    exception_queue = queue.Queue()
    
    def worker_thread():
        """Inner thread that actually runs the evaluation"""
        try:
            _seed_candidate_execution(execution_seed)
            result = _evaluate_single_fss_instance_impl(code_str, processing_times, n_jobs, n_machines, instance_idx)
            result["execution_seed"] = execution_seed
            result_queue.put(result)
        except Exception as e:
            exception_queue.put(e)
    
    # Start worker thread
    thread = threading.Thread(target=worker_thread)
    thread.daemon = True
    thread.start()
    
    # Wait for completion or timeout
    thread.join(timeout=timeout)
    
    # Check if thread completed
    if thread.is_alive():
        # Timeout occurred
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": f"Instance evaluation timeout after {timeout}s",
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    # Thread completed - get result
    if not exception_queue.empty():
        e = exception_queue.get()
        error_msg = f"{type(e).__name__}: {str(e)}" if str(e) else f"{type(e).__name__}"
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": error_msg,
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    if not result_queue.empty():
        return result_queue.get()
    
    return {
        "instance_idx": instance_idx,
        "success": False,
        "error": "No result from worker thread",
        "elapsed": timeout,
        "execution_seed": execution_seed,
    }


def _evaluate_single_fss_instance_impl(code_str, processing_times, n_jobs, n_machines, instance_idx):
    """Implementation of single FSS instance evaluation (called by timeout wrapper)"""
    try:
        import builtins as _builtins
        import time
        import numpy as _np
        
        start_time = time.time()
        
        # Execution environment for FSS solve_fssp function
        ns = {
            "__builtins__": _builtins.__dict__,
            "__name__": "__main__",
            "numpy": _np,
            "np": _np,
            "random": __import__("random"),
            "itertools": __import__("itertools"),
            "math": __import__("math"),
            "collections": __import__("collections"),
            "heapq": __import__("heapq"),
            "copy": __import__("copy"),
            "time": __import__("time"),
        }
        
        # Execute the user code and call the solver entirely inside the
        # output silencer so that any print() / fd-1 writes inside the
        # LLM-generated algorithm do not leak to the parent terminal.
        processing_times_array = _np.asarray(processing_times, dtype=_np.float64)
        with _silence_user_code_output():
            exec(code_str, ns, ns)
            solve_fssp_func = ns.get("solve_fssp")
            if not callable(solve_fssp_func):
                raise RuntimeError("No callable 'solve_fssp' function found")
            job_sequence = solve_fssp_func(int(n_jobs), int(n_machines), processing_times_array)
        
        # Validate and calculate makespan from the job sequence
        # This function checks all FSS constraints and calculates the actual makespan
        try:
            makespan = validate_and_calculate_fssp_makespan(
                job_sequence, 
                processing_times_array, 
                int(n_jobs), 
                int(n_machines)
            )
        except ValueError as ve:
            # Re-raise with more context about what went wrong
            raise ValueError(f"Invalid job sequence returned by solve_fssp: {ve}")
        
        result = {
            "instance_idx": instance_idx,
            "success": True,
            "makespan": float(makespan),
            "elapsed": time.time() - start_time
        }
        
        # Clear namespace to free memory
        del ns
        
        return result
        
    except Exception as e:
        import traceback
        # Capture detailed error information for debugging
        error_trace = traceback.format_exc()
        error_type = type(e).__name__
        error_msg = str(e)
        
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": f"{error_type}: {error_msg}",
            "traceback": error_trace,
            "elapsed": time.time() - start_time if 'start_time' in locals() else 0.0
        }


def _evaluate_single_cvrptw_instance(args):
    """Evaluate one CVRPTW instance with timeout enforcement - designed for ProcessPoolExecutor"""
    (code_str, depot_coords, depot_time_window, 
     customer_coords, customer_demands, customer_service_times, customer_time_windows,
     vehicle_capacity, instance_idx, timeout, execution_seed) = args
    
    import threading
    import queue
    
    # Container for result and error
    result_queue = queue.Queue()
    exception_queue = queue.Queue()
    
    def worker_thread():
        """Inner thread that actually runs the evaluation"""
        try:
            _seed_candidate_execution(execution_seed)
            result = _evaluate_single_cvrptw_instance_impl(
                code_str, depot_coords, depot_time_window,
                customer_coords, customer_demands, customer_service_times, customer_time_windows,
                vehicle_capacity, instance_idx
            )
            result["execution_seed"] = execution_seed
            result_queue.put(result)
        except Exception as e:
            exception_queue.put(e)
    
    # Start worker thread
    thread = threading.Thread(target=worker_thread)
    thread.daemon = True
    thread.start()
    
    # Wait for completion or timeout
    thread.join(timeout=timeout)
    
    # Check if thread completed
    if thread.is_alive():
        # Timeout occurred
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": f"Instance evaluation timeout after {timeout}s",
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    # Thread completed - get result
    if not exception_queue.empty():
        e = exception_queue.get()
        error_msg = f"{type(e).__name__}: {str(e)}" if str(e) else f"{type(e).__name__}"
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": error_msg,
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    if not result_queue.empty():
        return result_queue.get()
    
    return {
        "instance_idx": instance_idx,
        "success": False,
        "error": "No result from worker thread",
        "elapsed": timeout,
        "execution_seed": execution_seed,
    }


def _evaluate_single_cvrp_instance(args):
    """Evaluate one CVRP instance with timeout enforcement - designed for ProcessPoolExecutor"""
    (code_str, depot_coords, customer_coords, customer_demands, 
     vehicle_capacity, num_vehicles, instance_idx, timeout, execution_seed) = args
    
    import threading
    import queue
    
    # Container for result and error
    result_queue = queue.Queue()
    exception_queue = queue.Queue()
    
    def worker_thread():
        """Inner thread that actually runs the evaluation"""
        try:
            _seed_candidate_execution(execution_seed)
            result = _evaluate_single_cvrp_instance_impl(
                code_str, depot_coords, customer_coords, customer_demands,
                vehicle_capacity, num_vehicles, instance_idx
            )
            result["execution_seed"] = execution_seed
            result_queue.put(result)
        except Exception as e:
            exception_queue.put(e)
    
    # Start worker thread
    thread = threading.Thread(target=worker_thread)
    thread.daemon = True
    thread.start()
    
    # Wait for completion or timeout
    thread.join(timeout=timeout)
    
    # Check if thread completed
    if thread.is_alive():
        # Timeout occurred
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": f"Instance evaluation timeout after {timeout}s",
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    # Thread completed - get result
    if not exception_queue.empty():
        e = exception_queue.get()
        error_msg = f"{type(e).__name__}: {str(e)}" if str(e) else f"{type(e).__name__}"
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": error_msg,
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    if not result_queue.empty():
        return result_queue.get()
    
    return {
        "instance_idx": instance_idx,
        "success": False,
        "error": "No result from worker thread",
        "elapsed": timeout,
        "execution_seed": execution_seed,
    }


def _evaluate_single_cvrptw_instance_impl(code_str, depot_coords, depot_time_window,
                                           customer_coords, customer_demands, customer_service_times, 
                                           customer_time_windows, vehicle_capacity, instance_idx):
    """
    Evaluate a single CVRPTW instance by executing user code and validating the solution.
    
    Data Structure (0-based customer indexing with separate depot parameters):
        - depot_coords: tuple (x, y) for depot location
        - depot_time_window: tuple (early, late) for depot time window
        - customer_coords: list of tuples for customers 0 to n-1
        - customer_demands: list of demands for customers 0 to n-1
        - customer_service_times: numpy array for customers 0 to n-1
        - customer_time_windows: numpy array of shape (n, 2) for customers 0 to n-1
        - Expected output: routes with customer indices 0 to n-1
    
    Args:
        code_str: User's Python code containing solve_cvrptw function
        depot_coords: tuple (x, y) of depot coordinates
        depot_time_window: tuple (early, late) for depot
        customer_coords: list of tuples for customers indexed 0 to n-1
        customer_demands: list of int demands for customers indexed 0 to n-1
        customer_service_times: numpy array of service times for customers 0 to n-1
        customer_time_windows: numpy array of shape (n, 2) with [early, late] for customers 0 to n-1
        vehicle_capacity: int, max capacity per vehicle
        instance_idx: int, index of this instance
        
    Returns:
        dict with keys: instance_idx, success, total_distance, num_routes, [error, traceback]
    """
    start_time = time.time()
    
    try:
        import builtins as _builtins
        import numpy as _np
        
        # Build complete instance data for validation (depot at index 0)
        n_customers = len(customer_coords)
        
        # Build coordinates array: [depot, customer_0, customer_1, ...]
        coordinates = _np.array([depot_coords] + customer_coords)
        
        # Build demands array: [0, demand_0, demand_1, ...] (depot has 0 demand)
        demands_with_depot = _np.array([0] + customer_demands)
        
        # Build service times array: [0, customer_0_time, ...] (depot service time is 0)
        service_times_with_depot = _np.concatenate([[0.0], customer_service_times])
        
        # Build time windows array: [[depot_early, depot_late], [customer_0_early, customer_0_late], ...]
        time_windows_with_depot = _np.vstack([_np.array(depot_time_window).reshape(1, 2), customer_time_windows])
        
        # Build distance matrix
        distance_matrix = _np.linalg.norm(coordinates[:, _np.newaxis] - coordinates, axis=2)
        
        # Execution environment for CVRPTW solve_cvrptw function
        ns = {
            "__builtins__": _builtins.__dict__,
            "__name__": "__main__",
            "numpy": _np,
            "np": _np,
            "random": __import__("random"),
            "itertools": __import__("itertools"),
            "math": __import__("math"),
            "collections": __import__("collections"),
            "heapq": __import__("heapq"),
            "copy": __import__("copy"),
            "time": __import__("time"),
        }
        
        # Execute the user code and call the solver entirely inside the
        # output silencer so that any print() / fd-1 writes inside the
        # LLM-generated algorithm do not leak to the parent terminal.
        with _silence_user_code_output():
            exec(code_str, ns, ns)
            fn = ns.get("solve_cvrptw")
            if not callable(fn):
                raise ValueError("Function 'solve_cvrptw' not found in submitted code")
            routes = fn(
                depot_coords=depot_coords,
                depot_time_window=depot_time_window,
                customer_coords=customer_coords,
                customer_demands=customer_demands,
                customer_service_times=customer_service_times,
                customer_time_windows=customer_time_windows,
                capacity=vehicle_capacity
            )
        
        # Validate output format
        if not isinstance(routes, list):
            raise TypeError(f"Expected list of routes, got {type(routes)}")
        
        # Validate and calculate cost (use reconstructed arrays with depot at index 0)
        total_distance, is_valid, error_msg, violations = validate_and_calculate_cvrptw_cost(
            routes, demands_with_depot, distance_matrix, vehicle_capacity, 
            service_times_with_depot, time_windows_with_depot
        )
        
        if not is_valid:
            return {
                "instance_idx": instance_idx,
                "success": False,
                "error": f"Invalid solution: {error_msg}",
                "violations": violations,
                "elapsed": time.time() - start_time,
            }
        
        result = {
            "instance_idx": instance_idx,
            "success": True,
            "total_distance": total_distance,
            "num_routes": len([r for r in routes if r]),
            "elapsed": time.time() - start_time,
        }
        
        # Clear namespace to free memory
        del ns
        
        return result
        
    except Exception as e:
        error_msg = str(e)
        error_trace = traceback.format_exc()
        
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": f"{type(e).__name__}: {error_msg}",
            "traceback": error_trace,
            "elapsed": time.time() - start_time,
        }


def _evaluate_single_cvrp_instance_impl(code_str, depot_coords, customer_coords, 
                                         customer_demands, vehicle_capacity, 
                                         num_vehicles, instance_idx):
    """
    Evaluate a single CVRP instance by executing user code and validating the solution.
    
    Data Structure (0-based customer indexing):
        - customer_coords: list of tuples for customers 0 to n-1
          Example: [(x_0, y_0), (x_1, y_1), ...] where first tuple is customer 0
        - customer_demands: list of demands for customers 0 to n-1
          Example: [demand_0, demand_1, ...] where first element is customer 0's demand
        - Expected output: routes with customer indices 0 to n-1
          Example: [[0, 2], [1, 3]] means route 1 visits customers 0,2 and route 2 visits 1,3
    
    Args:
        code_str: User's Python code containing solve_cvrp function
        depot_coords: tuple (x, y) of depot coordinates
        customer_coords: list of tuples for customers indexed 0 to n-1
        customer_demands: list of int demands for customers indexed 0 to n-1
        vehicle_capacity: int, max capacity per vehicle
        num_vehicles: int or None, max number of vehicles (None = unlimited)
        instance_idx: int, index of this instance
        
    Returns:
        dict with keys: instance_idx, success, total_distance, num_routes, [error, traceback]
    """
    start_time = time.time()
    
    try:
        import builtins as _builtins
        import numpy as _np
        
        # Build complete instance data
        n_customers = len(customer_coords)
        
        # Build coordinates array for internal use: [depot, customer_0, customer_1, ...]
        # Internal index 0 = depot, indices 1 to n = customers 0 to n-1 (from LLM's perspective)
        coordinates = _np.array([depot_coords] + customer_coords)
        
        # Build demands array for internal use: [0, demand_0, demand_1, ...]
        # Internal index 0 = depot (demand 0), indices 1 to n = customers 0 to n-1 (from LLM's perspective)
        demands = _np.array([0] + customer_demands)
        
        # Build distance matrix (depot at index 0, customers at indices 1 to n)
        distance_matrix = _np.linalg.norm(coordinates[:, _np.newaxis] - coordinates, axis=2)
        
        # Execution environment for CVRP solve_cvrp function
        ns = {
            "__builtins__": _builtins.__dict__,
            "__name__": "__main__",
            "numpy": _np,
            "np": _np,
            "random": __import__("random"),
            "itertools": __import__("itertools"),
            "math": __import__("math"),
            "collections": __import__("collections"),
            "heapq": __import__("heapq"),
            "copy": __import__("copy"),
            "time": __import__("time"),
        }
        
        # Execute the user code and call the solver entirely inside the
        # output silencer so that any print() / fd-1 writes inside the
        # LLM-generated algorithm do not leak to the parent terminal.
        with _silence_user_code_output():
            exec(code_str, ns, ns)
            fn = ns.get("solve_cvrp")
            if not callable(fn):
                raise ValueError("Function 'solve_cvrp' not found in submitted code")
            routes = fn(
                depot_coords=depot_coords,
                customer_coords=customer_coords,
                customer_demands=customer_demands,
                vehicle_capacity=vehicle_capacity
            )
        
        # Validate output type
        if not isinstance(routes, (list, tuple)):
            raise ValueError(f"solve_cvrp must return a list of routes, got {type(routes).__name__}")
        
        # Convert to list of lists
        routes = [list(route) for route in routes]
        
        # Validate and calculate cost (no vehicle limit check - unlimited fleet)
        total_distance, is_valid, error_msg = validate_and_calculate_cvrp_cost(
            routes, demands, distance_matrix, vehicle_capacity
        )
        
        if not is_valid:
            raise ValueError(error_msg)
        
        result = {
            "instance_idx": instance_idx,
            "success": True,
            "total_distance": float(total_distance),
            "num_routes": len(routes),
            "elapsed": time.time() - start_time
        }
        
        # Clear namespace to free memory
        del ns
        
        return result
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        error_type = type(e).__name__
        error_msg = str(e)
        
        return {
            "instance_idx": instance_idx,
            "success": False,
            "error": f"{error_type}: {error_msg}",
            "traceback": error_trace,
            "elapsed": time.time() - start_time if 'start_time' in locals() else 0.0
        }


# ============================================================================
# QUADRATIC ASSIGNMENT PROBLEM (QAP) EVALUATION FUNCTIONS
# ============================================================================

def _evaluate_single_qap_instance(args):
    """Evaluate one QAP instance with timeout enforcement - designed for ProcessPoolExecutor"""
    (code_str, flow_matrix, distance_matrix, n_facilities, instance_idx, timeout,
     execution_seed) = args
    
    import threading
    import queue
    
    # Container for result and error
    result_queue = queue.Queue()
    exception_queue = queue.Queue()
    
    def worker_thread():
        """Inner thread that actually runs the evaluation"""
        try:
            _seed_candidate_execution(execution_seed)
            result = _evaluate_single_qap_instance_impl(
                code_str, flow_matrix, distance_matrix, n_facilities, instance_idx
            )
            result["execution_seed"] = execution_seed
            result_queue.put(result)
        except Exception as e:
            exception_queue.put(e)
    
    # Start worker thread
    thread = threading.Thread(target=worker_thread, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    
    # Check if thread is still alive (timeout occurred)
    if thread.is_alive():
        return {
            "success": False,
            "instance_idx": instance_idx,
            "error": f"Timeout after {timeout}s",
            "traceback": None,
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    # Check if exception occurred
    if not exception_queue.empty():
        exc = exception_queue.get()
        import traceback as tb
        return {
            "success": False,
            "instance_idx": instance_idx,
            "error": f"{type(exc).__name__}: {str(exc)}",
            "traceback": tb.format_exc(),
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }
    
    # Return result
    if not result_queue.empty():
        return result_queue.get()
    else:
        return {
            "success": False,
            "instance_idx": instance_idx,
            "error": "Worker thread completed but produced no result",
            "traceback": None,
            "elapsed": timeout,
            "execution_seed": execution_seed,
        }


def _evaluate_single_qap_instance_impl(code_str, flow_matrix, distance_matrix, n_facilities, instance_idx):
    """Implementation of single QAP instance evaluation (called by timeout wrapper)"""
    import time
    start_time = time.time()
    
    try:
        # Execution environment for QAP solve_qap function
        ns = {
            'np': np,
            'numpy': np,
            'random': random,
            'itertools': itertools,
            'math': math,
            'collections': collections,
            'heapq': heapq,
            'copy': copy,
            'time': time
        }
        
        # Execute the user code and call the solver entirely inside the
        # output silencer so that any print() / fd-1 writes inside the
        # LLM-generated algorithm do not leak to the parent terminal.
        try:
            with _silence_user_code_output():
                exec(code_str, ns)
        except Exception as e:
            raise RuntimeError(f"Code execution failed: {e}")

        fn = ns.get("solve_qap")
        if not callable(fn):
            raise RuntimeError("No callable 'solve_qap' found")

        # Call solve_qap with flow and distance matrices
        try:
            with _silence_user_code_output():
                assignment = fn(flow_matrix, distance_matrix)
        except Exception as e:
            raise RuntimeError(f"solve_qap execution failed: {e}")
        
        # Validate and calculate cost
        cost, is_valid, error_msg = validate_and_calculate_qap_cost(
            assignment, flow_matrix, distance_matrix, n_facilities
        )
        
        if not is_valid:
            return {
                "success": False,
                "instance_idx": instance_idx,
                "error": f"QAP constraint violation: {error_msg}",
                "traceback": None,
                "elapsed": time.time() - start_time
            }
        
        result = {
            "success": True,
            "instance_idx": instance_idx,
            "cost": float(cost),
            "elapsed": time.time() - start_time
        }
        
        # Clear namespace to free memory
        del ns
        
        return result
    
    except Exception as e:
        import traceback as tb
        error_trace = tb.format_exc()
        return {
            "success": False,
            "instance_idx": instance_idx,
            "error": str(e),
            "traceback": error_trace,
            "elapsed": time.time() - start_time if 'start_time' in locals() else 0.0
        }


# ============================================================================
# CONFIGURATION AND ENVIRONMENT SETUP
# ============================================================================
load_dotenv(find_dotenv())

# Default model from environment
DEFAULT_MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5-mini")
DEFAULT_CHILD_SEED = os.getenv("CHILD_RANDOM_SEED")
DEFAULT_CHILD_SEED = int(DEFAULT_CHILD_SEED) if (DEFAULT_CHILD_SEED and DEFAULT_CHILD_SEED.isdigit()) else None

# Limit BLAS threads in child processes to avoid oversubscription
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


class PersistentEvaluator:
    """
    Persistent evaluator that reuses a single ProcessPoolExecutor across multiple evaluations.
    
    This avoids the overhead of creating and destroying process pools for every algorithm evaluation,
    which is especially expensive on Windows with spawn context. Expected speedup: 5-10x.
    
    Usage:
        evaluator = PersistentEvaluator(config)
        for candidate in active_set:
            results = evaluator.evaluate(candidate.python_code)
        evaluator.cleanup()  # Call when done
    """
    
    def __init__(self, config: "ATLAS_config"):
        """Initialize persistent evaluator with configuration
        
        Args:
            config: ATLAS_config instance with all evaluation parameters
        """
        self.config = config
        # ATLAS_config.verbose is an int (0/1/2/3); PersistentEvaluator emits its
        # debug prints only when verbose level >= 2.
        self.verbose = (getattr(config, 'verbose', 0) or 0) >= 2
        self.executor = None
        self.max_workers = None
        self.fss_instances_cache = None  # Cache for FSS instances
        self.cvrp_instances_cache = None  # Cache for CVRP instances
        self.cvrptw_instances_cache = None  # Cache for CVRPTW instances
        self.qap_instances_cache = None  # Cache for QAP instances

        # Validation caches are generated lazily and never enter search fitness.
        self.validation_fss_instances_cache = None
        self.validation_cvrp_instances_cache = None
        self.validation_cvrptw_instances_cache = None
        self.validation_qap_instances_cache = None
        
        # Test set caches (generated on demand with different seed)
        self.test_fss_instances_cache = None
        self.test_cvrp_instances_cache = None
        self.test_cvrptw_instances_cache = None
        self.test_qap_instances_cache = None
        self._split_manifest_cache = {}
        self._reference_objectives_cache = {}
        
        # Load/generate instances based on problem type
        if config.problem_type == "FSS":
            self._generate_fss_instances_cache()
        elif config.problem_type == "CVRP":
            self._generate_cvrp_instances_cache()
        elif config.problem_type == "CVRPTW":
            self._generate_cvrptw_instances_cache()
        elif config.problem_type == "QAP":
            self._generate_qap_instances_cache()
        else:
            raise ValueError(f"Unknown problem_type: {config.problem_type}")
        
        # Initialize the process pool once
        self._initialize_pool()
    
    def _get_training_seed(self) -> int:
        """Get the training seed from config, with fallback to default 2024."""
        return getattr(self.config, 'training_seed', 2024)
    
    def _generate_fss_instances_cache(self):
        """Generate Flow Shop Scheduling instances"""
        training_seed = self._get_training_seed()
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {self.config.fss_n_instances} FSS instances (seed={training_seed})...")
        
        # FSSInstance is now defined in this file
        self.fss_instances_cache = []
        
        rng = np.random.RandomState(training_seed)
        
        for i in range(self.config.fss_n_instances):
            # Generate random processing times (matching LLM4AD: [min, max) exclusive upper bound)
            processing_times = rng.randint(
                self.config.fss_processing_min,
                self.config.fss_processing_max,
                size=(self.config.fss_n_jobs, self.config.fss_n_machines)
            ).astype(float)
            
            # Create instance with lower bound calculation
            instance = FSSInstance(
                processing_times=processing_times,
                n_jobs=self.config.fss_n_jobs,
                n_machines=self.config.fss_n_machines
            )
            
            self.fss_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] FSS instances cached in memory")
    
    def _generate_cvrp_instances_cache(self):
        """Generate CVRP instances"""
        training_seed = self._get_training_seed()
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {self.config.cvrp_n_instances} CVRP instances (seed={training_seed})...")
        
        self.cvrp_instances_cache = []
        
        rng = np.random.RandomState(training_seed)
        
        for i in range(self.config.cvrp_n_instances):
            # Generate coordinates: depot + customers
            n_cities = self.config.cvrp_n_customers + 1  # +1 for depot
            
            # Random coordinates in [coord_min, coord_max]
            coordinates = rng.uniform(
                self.config.cvrp_coord_min,
                self.config.cvrp_coord_max,
                size=(n_cities, 2)
            )
            
            # Random demands in [demand_min, demand_max] for customers
            demands = rng.randint(
                self.config.cvrp_demand_min,
                self.config.cvrp_demand_max + 1,
                size=n_cities
            )
            demands[0] = 0  # Depot has no demand
            
            # Create instance
            instance = CVRPInstance(
                coordinates=coordinates,
                demands=demands,
                capacity=self.config.cvrp_capacity
            )
            
            self.cvrp_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] CVRP instances cached in memory")
    
    def _generate_cvrptw_instances_cache(self):
        """Generate CVRPTW instances"""
        training_seed = self._get_training_seed()
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {self.config.cvrptw_n_instances} CVRPTW instances (seed={training_seed})...")
        
        self.cvrptw_instances_cache = []
        
        rng = np.random.RandomState(training_seed)
        
        for i in range(self.config.cvrptw_n_instances):
            n_customers = self.config.cvrptw_n_customers
            n_nodes = n_customers + 1  # +1 for depot
            
            # Generate coordinates uniformly in [0, 1]
            depot_coords = tuple(rng.uniform(
                self.config.cvrptw_coord_min,
                self.config.cvrptw_coord_max,
                size=2
            ))
            
            customer_coords = [
                tuple(rng.uniform(
                    self.config.cvrptw_coord_min,
                    self.config.cvrptw_coord_max,
                    size=2
                ))
                for _ in range(n_customers)
            ]
            
            # Generate demands: depot=0, customers random [1, 10)
            customer_demands = rng.randint(
                self.config.cvrptw_demand_min,
                self.config.cvrptw_demand_max,
                size=n_customers
            ).tolist()
            
            # Build coordinates array for distance calculation
            all_coords = np.array([depot_coords] + customer_coords)
            distance_matrix = np.linalg.norm(
                all_coords[:, np.newaxis] - all_coords, axis=2
            )
            
            # Generate service times: depot=0, customers in [0.15, 0.20)
            service_times = np.zeros(n_nodes)
            service_times[1:] = rng.uniform(
                self.config.cvrptw_service_time_min,
                self.config.cvrptw_service_time_max,
                size=n_customers
            )
            
            # Generate time windows (matching LLM4AD formula)
            time_windows = np.zeros((n_nodes, 2))
            time_windows[0] = [0.0, self.config.cvrptw_max_time]  # Depot: [0, max_time]
            
            # Get distances from depot to all customers (indices 1 to n_nodes-1 in distance_matrix)
            d0i = distance_matrix[0, 1:]  # Shape: (n_customers,)
            
            # Time window lengths for all customers: random in [0.15, 0.20)
            node_lengthTW = rng.uniform(
                self.config.cvrptw_time_window_length_min,
                self.config.cvrptw_time_window_length_max,
                size=n_customers
            )
            
            # LLM4AD formula for early time multiplier:
            # ei = random * (((max_time - service_time - tw_length) / d0i - 1) - 1) + 1
            # This creates early times that are >= depot_distance (vehicle may need to wait)
            max_time = self.config.cvrptw_max_time
            node_service_times = service_times[1:]  # Service times for customers only
            ei = rng.rand(n_customers) * (((max_time - node_service_times - node_lengthTW) / d0i - 1) - 1) + 1
            
            # Early time = multiplier * distance from depot
            node_earlyTW = ei * d0i
            node_lateTW = node_earlyTW + node_lengthTW
            
            # Assign to time_windows array (customers are at indices 1 to n_nodes-1)
            time_windows[1:, 0] = node_earlyTW
            time_windows[1:, 1] = node_lateTW
            
            instance = CVRPTWInstance(
                depot_coords=depot_coords,
                customer_coords=customer_coords,
                demands=customer_demands,
                capacity=self.config.cvrptw_capacity,
                service_times=service_times,
                time_windows=time_windows,
                max_time=self.config.cvrptw_max_time
            )
            
            self.cvrptw_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] CVRPTW instances cached in memory")
    
    def _generate_qap_instances_cache(self):
        """Generate QAP instances with symmetric flow and distance matrices"""
        training_seed = self._get_training_seed()
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {self.config.qap_n_instances} QAP instances (seed={training_seed})...")
        
        self.qap_instances_cache = []
        
        rng = np.random.RandomState(training_seed)
        
        for i in range(self.config.qap_n_instances):
            n = self.config.qap_n_facilities
            
            # Generate random flow matrix (symmetric with zero diagonal)
            flow_matrix = rng.randint(
                self.config.qap_matrix_min,
                self.config.qap_matrix_max + 1,
                size=(n, n)
            )
            flow_matrix = (flow_matrix + flow_matrix.T) // 2  # Make symmetric (integer division)
            np.fill_diagonal(flow_matrix, 0)  # Zero diagonal
            
            # Generate random distance matrix (symmetric with zero diagonal)
            distance_matrix = rng.randint(
                self.config.qap_matrix_min,
                self.config.qap_matrix_max + 1,
                size=(n, n)
            )
            distance_matrix = (distance_matrix + distance_matrix.T) // 2  # Make symmetric (integer division)
            np.fill_diagonal(distance_matrix, 0)  # Zero diagonal
            
            instance = QAPInstance(
                flow_matrix=flow_matrix,
                distance_matrix=distance_matrix,
                n_facilities=n
            )
            
            self.qap_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] QAP instances cached in memory")
    
    def _initialize_pool(self):
        """Initialize the ProcessPoolExecutor once"""
        # Determine number of instances to evaluate based on problem type
        if self.config.problem_type == "FSS":
            n_instances = self.config.fss_n_instances
        elif self.config.problem_type == "CVRP":
            n_instances = self.config.cvrp_n_instances
        elif self.config.problem_type == "CVRPTW":
            n_instances = self.config.cvrptw_n_instances
        elif self.config.problem_type == "QAP":
            n_instances = self.config.qap_n_instances
        else:
            raise ValueError(f"Unknown problem_type: {self.config.problem_type}")
        
        # Calculate optimal worker count
        cpu_count = mp.cpu_count()
        if self.config.max_workers is None:
            # Auto-detect: use min(CPU cores, instances) for optimal resource usage
            self.max_workers = min(cpu_count, n_instances)
        else:
            # User-specified: cap at both CPU cores and instances
            self.max_workers = min(self.config.max_workers, cpu_count, n_instances)
        
        # Store memory limit for use in pool workers
        self.memory_limit_mb = getattr(self.config, 'max_memory_per_worker_mb', 0)
        
        # Create the process pool once
        # Uses fork context on Linux/WSL: children inherit reference memory (COW),
        # so there is NO reimporting of torch/transformers in each worker.
        # Memory limit is applied via pool initializer using resource.setrlimit.
        try:
            # The released resource-control protocol is defined for Linux/WSL2.
            import sys
            if not sys.platform.startswith('linux'):
                raise RuntimeError(
                    "This framework requires Linux/WSL2 for its forkserver and "
                    "RLIMIT_AS resource-control protocol. Unsupported platforms "
                    "must use Linux; on Windows, run inside WSL2: wsl -d Ubuntu"
                )
            mp_context = mp.get_context("forkserver")
            
            pool_kwargs = {
                'max_workers': self.max_workers,
                'mp_context': mp_context,
            }
            if self.memory_limit_mb > 0:
                pool_kwargs['initializer'] = _apply_memory_limit_in_child
                pool_kwargs['initargs'] = (self.memory_limit_mb,)
            
            self.executor = ProcessPoolExecutor(**pool_kwargs)
            if self.verbose:
                mem_info = f", memory_limit={self.memory_limit_mb}MB" if self.memory_limit_mb > 0 else ""
                print(f"[PersistentEvaluator] Initialized process pool with {self.max_workers} workers (fork){mem_info}")
        except Exception as e:
            print(f"[PersistentEvaluator] Error initializing pool: {e}")
            raise
    
    def _restart_pool(self):
        """Restart the process pool (after cancellations or errors).
        
        CRITICAL: This is necessary to kill zombie threads that survive timeout.
        When a thread times out, it continues running (Python threads cannot be killed).
        The only way to clean them up is to terminate the worker processes entirely.
        """
        try:
            # Shutdown old pool - this will terminate worker processes
            if self.executor is not None:
                try:
                    # First try graceful shutdown with cancel
                    self.executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass  # Ignore shutdown errors
                
                # Force garbage collection to help clean up
                gc.collect()
                
                # Small delay to allow OS to clean up processes
                time.sleep(0.1)
            
            # Create new pool with fresh workers (fork context + memory limit)
            pool_kwargs = {
                'max_workers': self.max_workers,
                'mp_context': mp.get_context("forkserver"),
            }
            if self.memory_limit_mb > 0:
                pool_kwargs['initializer'] = _apply_memory_limit_in_child
                pool_kwargs['initargs'] = (self.memory_limit_mb,)
            
            self.executor = ProcessPoolExecutor(**pool_kwargs)
            if self.verbose:
                print(f"[PersistentEvaluator] Process pool restarted with {self.max_workers} workers")
        except Exception as e:
            print(f"[PersistentEvaluator] Error restarting pool: {e}")
            self.executor = None
            raise
    
    def _compute_algorithm_timeout(self, n_instances: Optional[int] = None) -> float:
        """Auto-derive the OUTER per-algorithm wall-clock deadline.

        Formula:
            ceil(n_instances / actual_workers) * timeout_per_instance * 1.5 + 30

        The 1.5x multiplier (50% slack) and 30s overhead are intentionally
        generous to absorb worker startup jitter, uneven batch sizes, and
        result-collection overhead — they prevent false-positive timeouts
        when n_instances is not a multiple of actual_workers.

        This timeout is NOT user-tunable. It is derived from `timeout_per_instance`
        (which the user does control) and the runtime worker/instance counts.

        Args:
            n_instances: Number of instances for the current evaluation. If None,
                the active problem's training n_instances is used.
        """
        if n_instances is None:
            pt = self.config.problem_type
            if pt == "FSS":
                n_instances = self.config.fss_n_instances
            elif pt == "CVRP":
                n_instances = self.config.cvrp_n_instances
            elif pt == "CVRPTW":
                n_instances = self.config.cvrptw_n_instances
            elif pt == "QAP":
                n_instances = self.config.qap_n_instances
            else:
                n_instances = 1
        actual_workers = max(1, min(self.max_workers or 1, n_instances))
        batches = math.ceil(n_instances / actual_workers)
        return batches * float(self.config.timeout_per_instance) * 1.5 + 30.0

    def evaluate(
        self,
        code_str: str,
        *,
        _instances: Optional[list] = None,
        _split: str = "training",
    ) -> Dict[str, Any]:
        """
        Evaluate an algorithm using the persistent process pool.
        
        Args:
            code_str: Python code containing the problem-specific solver function
        
        Returns:
            Dictionary with evaluation results (same format as evaluate_in_isolation)
        """
        # ── Hard watchdog: detect fork deadlocks ──────────────────────────
        # When forked workers inherit a locked mutex, submit()/wait() can
        # block *forever*.  SIGALRM fires after a generous wall-clock limit
        # and forces recovery (pool restart + fail this evaluation).
        if _instances is None:
            training_cache = {
                "FSS": self.fss_instances_cache,
                "CVRP": self.cvrp_instances_cache,
                "CVRPTW": self.cvrptw_instances_cache,
                "QAP": self.qap_instances_cache,
            }.get(self.config.problem_type)
            active_n_instances = len(training_cache or [])
        else:
            active_n_instances = len(_instances)
        if active_n_instances <= 0:
            return {
                "success": False,
                "error": f"No {_split} instances are available for evaluation",
                "instances": 0,
                "total_attempted": 0,
                "per_instance": [],
                "per_instance_runtime_s": [],
                "per_instance_records": [],
                "instance_errors": {},
            }

        _watchdog_budget = int(
            self._compute_algorithm_timeout(active_n_instances) * 2  # 2× the auto-derived algorithm timeout
            + 120                                  # + safety margin
        )
        _prev_alarm_handler = signal.SIG_DFL
        _prev_alarm_remaining = 0
        try:
            def _watchdog_handler(signum, frame):
                raise TimeoutError(
                    f"[Watchdog] Evaluation exceeded hard wall-clock limit "
                    f"of {_watchdog_budget}s — possible fork deadlock.  "
                    f"Restarting pool."
                )
            _prev_alarm_handler = signal.signal(signal.SIGALRM, _watchdog_handler)
            _prev_alarm_remaining = signal.alarm(_watchdog_budget)
        except (OSError, AttributeError):
            pass  # SIGALRM not available (Windows) — skip watchdog

        try:
            return self._evaluate_inner(
                code_str,
                instances_to_use=_instances,
                split=_split,
            )
        except TimeoutError as wte:
            # Watchdog fired — pool is likely deadlocked
            print(f"[PersistentEvaluator] WATCHDOG TIMEOUT: {wte}")
            print(f"[PersistentEvaluator] Attempting emergency pool restart...")
            gc.collect()
            try:
                self._restart_pool()
            except Exception as re_err:
                print(f"[PersistentEvaluator] Emergency restart failed: {re_err}")
            return {
                "success": False,
                "error": str(wte),
                "instances": 0,
                "total_attempted": None,
                "planned_instances": active_n_instances,
                "submitted_instances": None,
                "observed_instances": None,
                "evaluation_attempted": None,
                "evaluation_state": "attempt_status_unknown",
                "per_instance": [None] * active_n_instances,
                "per_instance_runtime_s": [None] * active_n_instances,
                "per_instance_records": [
                    {
                        "instance_index": index,
                        "observed": False,
                        "success": False,
                        "constraint_valid": None,
                        "objective": None,
                        "runtime_s": None,
                        "execution_seed": derive_execution_seed(
                            getattr(self.config, "evaluation_random_seed", 0),
                            _split,
                            index,
                        ),
                        "failure_type": "collection_error",
                        "error": str(wte),
                    }
                    for index in range(active_n_instances)
                ],
                "instance_errors": {
                    index: {
                        "error": str(wte),
                        "traceback": None,
                        "scope": "evaluation_watchdog",
                        "failure_type": "collection_error",
                    }
                    for index in range(active_n_instances)
                },
            }
        finally:
            # Cancel alarm and restore previous handler
            try:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, _prev_alarm_handler)
                if _prev_alarm_remaining > 0:
                    signal.alarm(_prev_alarm_remaining)
            except (OSError, AttributeError):
                pass

    def _evaluate_inner(
        self,
        code_str: str,
        *,
        instances_to_use: Optional[list] = None,
        split: str = "training",
    ) -> Dict[str, Any]:
        """Inner evaluation logic (called under watchdog protection)."""
        # Check if pool exists and is healthy
        if self.executor is None:
            if self.verbose:
                print("[PersistentEvaluator] Process pool is None, attempting to reinitialize...")
            try:
                self._initialize_pool()
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Cannot initialize process pool: {e}",
                    "total_attempted": 0,
                    "submitted_instances": 0,
                    "observed_instances": 0,
                    "evaluation_attempted": False,
                    "evaluation_state": "not_attempted",
                }
        
        # Check if executor is shutdown (use hasattr to avoid AttributeError)
        try:
            # Try to access the _shutdown attribute if it exists
            if hasattr(self.executor, '_shutdown') and self.executor._shutdown:
                if self.verbose:
                    print("[PersistentEvaluator] Process pool was shutdown, restarting...")
                self._restart_pool()
        except Exception as e:
            # If checking fails, try to restart anyway
            if self.verbose:
                print(f"[PersistentEvaluator] Health check failed: {e}, restarting pool...")
            try:
                self._restart_pool()
            except Exception as restart_err:
                return {
                    "success": False,
                    "error": f"Cannot restart process pool: {restart_err}",
                    "total_attempted": 0,
                    "submitted_instances": 0,
                    "observed_instances": 0,
                    "evaluation_attempted": False,
                    "evaluation_state": "not_attempted",
                }
        
        planned_instance_count = None
        submitted_count = 0
        observed_count = 0
        try:
            # Search uses the training cache. Held-out wrappers pass a distinct,
            # immutable validation/test cache explicitly.
            if instances_to_use is None:
                if self.config.problem_type == "FSS":
                    instances_to_use = self.fss_instances_cache
                elif self.config.problem_type == "CVRP":
                    instances_to_use = self.cvrp_instances_cache
                elif self.config.problem_type == "CVRPTW":
                    instances_to_use = self.cvrptw_instances_cache
                elif self.config.problem_type == "QAP":
                    instances_to_use = self.qap_instances_cache
                else:
                    raise ValueError(f"Unknown problem_type: {self.config.problem_type}")
            planned_instance_count = len(instances_to_use)

            execution_seed_base = int(
                getattr(self.config, "evaluation_random_seed", 0)
            )
            execution_seeds = [
                derive_execution_seed(execution_seed_base, split, idx)
                for idx in range(len(instances_to_use))
            ]
            instance_hashes = [
                _instance_sha256(self.config.problem_type, instance)
                for instance in instances_to_use
            ]
            
            # Prepare task arguments for all instances
            tasks = []
            if self.config.problem_type == "FSS":
                for idx, instance in enumerate(instances_to_use):
                    processing_times = instance.processing_times
                    n_jobs = instance.n_jobs
                    n_machines = instance.n_machines
                    # Add timeout parameter to task
                    tasks.append((code_str, processing_times, n_jobs, n_machines,
                                  idx, self.config.timeout_per_instance,
                                  execution_seeds[idx]))
            elif self.config.problem_type == "CVRP":
                for idx, instance in enumerate(instances_to_use):
                    depot_coords = instance.coordinates[0]  # First coordinate is depot
                    customer_coords = [tuple(c) for c in instance.coordinates[1:]]  # Remaining are customers
                    customer_demands = list(instance.demands[1:])  # Demands excluding depot
                    # Add timeout parameter to task (num_vehicles hardcoded to None = unlimited)
                    tasks.append((code_str, tuple(depot_coords), customer_coords,
                                  customer_demands, instance.capacity, None, idx,
                                  self.config.timeout_per_instance,
                                  execution_seeds[idx]))
            elif self.config.problem_type == "CVRPTW":
                for idx, instance in enumerate(instances_to_use):
                    depot_coords = instance.depot_coords
                    depot_time_window = tuple(instance.time_windows[0])  # Depot time window at index 0
                    customer_coords = instance.customer_coords
                    customer_demands = instance.demands
                    customer_service_times = instance.service_times[1:]  # Customer service times (exclude depot)
                    customer_time_windows = instance.time_windows[1:]  # Customer time windows (exclude depot)
                    vehicle_capacity = instance.capacity
                    tasks.append((code_str, depot_coords, depot_time_window,
                                 customer_coords, customer_demands, customer_service_times, customer_time_windows,
                                 vehicle_capacity, idx,
                                 self.config.timeout_per_instance,
                                 execution_seeds[idx]))
            elif self.config.problem_type == "QAP":
                for idx, instance in enumerate(instances_to_use):
                    flow_matrix = instance.flow_matrix
                    distance_matrix = instance.distance_matrix
                    n_facilities = instance.n_facilities
                    tasks.append((code_str, flow_matrix, distance_matrix,
                                  n_facilities, idx,
                                  self.config.timeout_per_instance,
                                  execution_seeds[idx]))
            # Submit all tasks to the persistent pool
            start_time = time.time()
            
            if self.config.problem_type == "FSS":
                worker_function, instance_index_position = (
                    _evaluate_single_fss_instance, 4
                )
            elif self.config.problem_type == "CVRP":
                worker_function, instance_index_position = (
                    _evaluate_single_cvrp_instance, 6
                )
            elif self.config.problem_type == "CVRPTW":
                worker_function, instance_index_position = (
                    _evaluate_single_cvrptw_instance, 8
                )
            elif self.config.problem_type == "QAP":
                worker_function, instance_index_position = (
                    _evaluate_single_qap_instance, 4
                )
            else:
                raise ValueError(f"Unknown problem_type: {self.config.problem_type}")

            # Submit explicitly so a mid-submission failure retains the exact
            # number of instances handed to the worker pool.
            future_to_idx = {}
            for task in tasks:
                future = self.executor.submit(worker_function, task)
                future_to_idx[future] = task[instance_index_position]
                submitted_count += 1
            
            # Clear tasks to free memory (data is already in futures)
            del tasks
            
            # Collect results with proper timeout handling
            per_instance = [None] * len(instances_to_use)
            per_instance_runtime_s = [None] * len(instances_to_use)
            results = [None] * len(instances_to_use)
            observed_flags = [False] * len(instances_to_use)
            instance_errors = {}  # Track errors for each failed instance
            had_timeout = False  # Track if any instance timed out (zombie thread risk)
            
            # Calculate deadline for all evaluations.
            # Auto-derived from per-instance timeout, the actual worker count, and
            # n_instances. Instances run in PARALLEL but in batches of `max_workers`,
            # so the total time is ceil(n_instances/workers) * timeout_per_instance,
            # padded with 50% slack + 30s overhead inside _compute_algorithm_timeout().
            deadline = start_time + self._compute_algorithm_timeout(len(instances_to_use))
            
            # Process futures as they complete, with proper timeout handling
            remaining_futures = set(future_to_idx.keys())
            no_progress_count = 0  # Track iterations without progress
            max_no_progress = 3  # Allow several wait cycles before declaring workers hung
            collection_abort_reason = None
            
            while remaining_futures and time.time() < deadline:
                # Calculate remaining time
                remaining_time = max(0.1, deadline - time.time())
                
                try:
                    # Wait for next future to complete (with timeout)
                    done, remaining_futures = wait(
                        remaining_futures, 
                        timeout=min(remaining_time, self.config.timeout_per_instance),
                        return_when=FIRST_COMPLETED
                    )
                    
                    # Check if any futures completed
                    if not done:
                        no_progress_count += 1
                        if self.verbose:
                            print(f"[PersistentEvaluator] No futures completed in iteration {no_progress_count}/{max_no_progress}")
                        
                        # If stuck for too long, assume workers are hung - restart pool
                        if no_progress_count >= max_no_progress:
                            if self.verbose:
                                print(f"[PersistentEvaluator] Workers appear hung, restarting pool...")

                            collection_abort_reason = (
                                "Instance evaluation cancelled because the worker pool "
                                "made no progress for three collection intervals"
                            )
                            
                            # Cancel all futures
                            for future in remaining_futures:
                                try:
                                    future.cancel()
                                except Exception:
                                    pass
                            
                            # Restart pool to kill hung workers
                            self._restart_pool()
                            
                            # Break and return partial results
                            break
                    else:
                        # Progress made - reset counter
                        no_progress_count = 0
                    
                    # Process completed futures
                    for future in done:
                        try:
                            result = future.result(timeout=0.1)
                            instance_idx = result["instance_idx"]
                            observed_flags[instance_idx] = True
                            observed_count += 1
                            raw_runtime = result.get("elapsed")
                            if isinstance(raw_runtime, (int, float)) and np.isfinite(raw_runtime):
                                per_instance_runtime_s[instance_idx] = max(
                                    0.0, float(raw_runtime)
                                )
                            
                            if result["success"]:
                                if self.config.problem_type == "FSS":
                                    # FSS uses makespan as the cost to minimize
                                    results[instance_idx] = result["makespan"]
                                    per_instance[instance_idx] = result["makespan"]
                                elif self.config.problem_type == "CVRP":
                                    # CVRP uses total_distance as the cost to minimize
                                    results[instance_idx] = result["total_distance"]
                                    per_instance[instance_idx] = result["total_distance"]
                                elif self.config.problem_type == "CVRPTW":
                                    # CVRPTW uses total_distance as the cost to minimize (same as CVRP)
                                    results[instance_idx] = result["total_distance"]
                                    per_instance[instance_idx] = result["total_distance"]
                                elif self.config.problem_type == "QAP":
                                    # QAP uses cost as the objective to minimize
                                    results[instance_idx] = result["cost"]
                                    per_instance[instance_idx] = result["cost"]
                                else:
                                    raise ValueError(f"Unknown problem_type: {self.config.problem_type}")
                            else:
                                # Instance evaluation failed - preserve error details
                                results[instance_idx] = None
                                per_instance[instance_idx] = None
                                
                                # Collect error information
                                error_msg = result.get("error", "Unknown error")
                                error_trace = result.get("traceback", None)
                                is_memory_limit = (
                                    'memoryerror' in error_msg.lower()
                                    or 'MemoryError' in (error_trace or '')
                                )
                                instance_errors[instance_idx] = {
                                    "error": error_msg,
                                    "traceback": error_trace,
                                    "is_memory_limit": is_memory_limit,
                                    "failure_type": _classify_failure(
                                        error_msg,
                                        error_trace,
                                        is_memory_limit=is_memory_limit,
                                    ),
                                    "runtime_s": per_instance_runtime_s[instance_idx],
                                    "execution_seed": execution_seeds[instance_idx],
                                }
                                
                                # CRITICAL: Track if this was a timeout (zombie thread risk)
                                # When a thread times out, it keeps running as a zombie
                                if "timeout" in error_msg.lower():
                                    had_timeout = True
                                
                                # Log detailed error information for debugging
                                if self.verbose:
                                    print(f"[PersistentEvaluator] Instance {instance_idx} failed:")
                                    print(f"  Error: {error_msg}")
                                    if error_trace:
                                        print(f"  Traceback:\n{error_trace}")
                            
                            # CRITICAL: Clear result to free memory immediately
                            del result
                        
                        except Exception as e:
                            # CandidateAlgorithm future raised exception during result retrieval
                            instance_idx = future_to_idx.get(future, -1)
                            if instance_idx >= 0:
                                observed_flags[instance_idx] = True
                                observed_count += 1
                                results[instance_idx] = None
                                per_instance[instance_idx] = None
                                
                                # Collect exception information
                                import traceback as tb
                                error_msg = f"{type(e).__name__}: {str(e)}"
                                error_trace = tb.format_exc()
                                
                                # Check if this is a memory limit kill
                                is_mem_kill = (
                                    isinstance(e, MemoryError) or
                                    'MemoryError' in type(e).__name__ or
                                    'memoryerror' in error_msg.lower() or
                                    'BrokenProcessPool' in error_msg
                                )
                                
                                instance_errors[instance_idx] = {
                                    "error": error_msg,
                                    "traceback": error_trace,
                                    "is_memory_limit": is_mem_kill,
                                    "failure_type": _classify_failure(
                                        error_msg,
                                        error_trace,
                                        is_memory_limit=is_mem_kill,
                                    ),
                                    "runtime_s": None,
                                    "execution_seed": execution_seeds[instance_idx],
                                }
                            
                            # Log the exception details
                            if self.verbose:
                                print(f"[PersistentEvaluator] Future for instance {instance_idx} raised exception:")
                                print(f"  Error: {type(e).__name__}: {e}")
                                print(f"  Traceback:\n{error_trace}")
                        
                        finally:
                            # CRITICAL: Remove future from dictionary to free memory
                            if future in future_to_idx:
                                del future_to_idx[future]
                    
                    # Clear done set to free memory
                    if done:
                        del done
                    
                    # If no futures remaining, break
                    if not remaining_futures:
                        break
                
                except Exception as e:
                    if self.verbose:
                        print(f"[PersistentEvaluator] Error waiting for futures: {e}")
                    collection_abort_reason = (
                        "Instance evaluation cancelled because result collection "
                        f"failed: {type(e).__name__}: {e}"
                    )
                    break
            
            # Cancel any remaining futures that didn't complete
            if remaining_futures:
                unfinished_count = len(remaining_futures)
                if collection_abort_reason is None:
                    if time.time() >= deadline:
                        collection_abort_reason = (
                            "Instance evaluation cancelled because the outer "
                            "per-algorithm deadline was exceeded"
                        )
                    else:
                        collection_abort_reason = (
                            "Instance evaluation cancelled before a result was returned"
                        )
                if self.verbose:
                    print(f"[PersistentEvaluator] Cancelling {unfinished_count} unfinished futures...")
                
                for future in remaining_futures:
                    instance_idx = future_to_idx.get(future, -1)
                    if instance_idx >= 0:
                        results[instance_idx] = None
                        per_instance[instance_idx] = None
                        instance_errors.setdefault(
                            instance_idx,
                            {
                                "error": collection_abort_reason,
                                "traceback": None,
                                "is_memory_limit": False,
                                "scope": "instance_collection",
                                "failure_type": _classify_failure(
                                    collection_abort_reason,
                                    scope="instance_collection",
                                ),
                                "runtime_s": None,
                                "execution_seed": execution_seeds[instance_idx],
                            },
                        )
                    try:
                        future.cancel()
                    except Exception:
                        pass  # Ignore errors during cancellation
                    finally:
                        # Clean up future from dictionary
                        if future in future_to_idx:
                            del future_to_idx[future]
                
                # If we had to cancel futures, the pool might be in a bad state
                # Restart it to ensure clean state for next evaluation
                if unfinished_count > 0:
                    if self.verbose:
                        print(f"[PersistentEvaluator] Restarting process pool after cancellations...")
                    self._restart_pool()
                    had_timeout = True  # Treat cancellations as potential zombie threads
            
            # CRITICAL: If ANY instance timed out, restart the pool to kill zombie threads
            # Thread-based timeout cannot kill the running thread - it becomes a zombie
            # The only way to clean up is to terminate the entire worker process
            if had_timeout:
                if self.verbose:
                    print(f"[PersistentEvaluator] Restarting pool after timeout(s) to kill zombie threads...")
                self._restart_pool()
            
            # Clear future dictionary and instances to free memory
            del future_to_idx
            del remaining_futures
            del instances_to_use
            
            # Force garbage collection after cleanup to free memory
            gc.collect()
            
            elapsed = time.time() - start_time
            
            # Calculate statistics
            # CRITICAL: ALL instances must pass - any failure = complete failure
            # An unreliable algorithm that works on some instances but fails on others is unacceptable
            valid = [c for c in per_instance if c is not None]
            failed_count = len(per_instance) - len(valid)
            per_instance_records = []
            for instance_idx, objective in enumerate(per_instance):
                error_info = instance_errors.get(instance_idx, {})
                record_success = objective is not None
                per_instance_records.append({
                    "instance_index": instance_idx,
                    "instance_sha256": instance_hashes[instance_idx],
                    "observed": bool(observed_flags[instance_idx]),
                    "success": record_success,
                    "constraint_valid": (
                        record_success if observed_flags[instance_idx] else None
                    ),
                    "objective": (
                        float(objective) if record_success else None
                    ),
                    "runtime_s": per_instance_runtime_s[instance_idx],
                    "execution_seed": execution_seeds[instance_idx],
                    "failure_type": (
                        None if record_success else error_info.get(
                            "failure_type", "execution_error"
                        )
                    ),
                    "error": None if record_success else error_info.get(
                        "error", "No result returned"
                    ),
                })
            
            if valid and failed_count == 0:
                # All instances passed - calculate objective_value normally
                avg_val = sum(valid) / len(valid)
                std_val = float(np.std(valid)) if len(valid) > 1 else float("nan")
                result = {
                    "instances": int(len(valid)),
                    "total_attempted": int(len(per_instance)),
                    "planned_instances": int(len(per_instance)),
                    "submitted_instances": int(submitted_count),
                    "observed_instances": int(observed_count),
                    "evaluation_attempted": True,
                    "evaluation_state": "completed",
                    "avg": float(avg_val),
                    "std": float(std_val),
                    "min": float(min(valid)),
                    "max": float(max(valid)),
                    "objective_value": float(avg_val),  # Minimization: objective_value = actual cost (lower is better)
                    "elapsed_s": float(elapsed),
                    "per_instance": [None if v is None else float(v) for v in per_instance],
                    "per_instance_runtime_s": per_instance_runtime_s,
                    "per_instance_records": per_instance_records,
                    "instance_errors": {},
                    "split": split,
                }
                
                # CRITICAL: Force garbage collection after each evaluation to free memory
                gc.collect()
                
                return {"success": True, **result}
            else:
                # FAILURE: Either all instances failed, or some instances failed (partial failure)
                # An unreliable algorithm is unacceptable - any failure = complete failure
                if failed_count > 0 and len(valid) > 0:
                    # Partial failure - some instances passed but not all
                    error_summary = f"Partial failure: {failed_count}/{len(per_instance)} instances failed (unreliable algorithm)"
                else:
                    # All instances failed
                    error_summary = "All instances failed"
                
                if instance_errors:
                    # Get unique error types
                    error_types = {}
                    for idx, err_info in instance_errors.items():
                        error_msg = err_info.get("error", "Unknown")
                        error_types[error_msg] = error_types.get(error_msg, 0) + 1
                    
                    # Build error summary
                    error_summary += ":\n"
                    for err_msg, count in error_types.items():
                        error_summary += f"  [{count} instance(s)] {err_msg}\n"
                    
                    # Include first traceback as example
                    first_error = next(iter(instance_errors.values()))
                    if first_error.get("traceback"):
                        error_summary += f"\nExample traceback (instance {next(iter(instance_errors.keys()))}):\n"
                        error_summary += first_error["traceback"]
                else:
                    # No error details captured - this shouldn't happen
                    error_summary += " (no error details captured - possible silent failure or timeout)"
                    error_summary += f"\n  Total instances attempted: {len(per_instance)}"
                    error_summary += f"\n  Valid results: {len(valid)}"
                    error_summary += f"\n  Note: Check for silent failures, infinite loops, or memory issues"
                
                result = {
                    "instances": int(len(valid)),  # Report how many actually passed (for debugging)
                    "total_attempted": int(len(per_instance)),
                    "planned_instances": int(len(per_instance)),
                    "submitted_instances": int(submitted_count),
                    "observed_instances": int(observed_count),
                    "evaluation_attempted": True,
                    "evaluation_state": "completed",
                    "avg": float("inf"),
                    "std": float("nan"),
                    "min": float("inf"),
                    "max": float("inf"),
                    "objective_value": float("inf"),  # Minimization: failed = infinite cost
                    "elapsed_s": float(elapsed),
                    "per_instance": [None if v is None else float(v) for v in per_instance],
                    "per_instance_runtime_s": per_instance_runtime_s,
                    "per_instance_records": per_instance_records,
                    "split": split,
                    "error": error_summary,  # Include detailed error information
                    "instance_errors": instance_errors,  # Include per-instance error details
                }
                
                # Check if any instance error was a memory limit kill
                any_mem_limit = any(
                    err_info.get("is_memory_limit", False)
                    for err_info in instance_errors.values()
                )
                if any_mem_limit or 'memoryerror' in error_summary.lower():
                    result["is_memory_limit"] = True
                    result["memory_limit_mb"] = self.memory_limit_mb
                
                # CRITICAL: Force garbage collection after failed evaluation
                gc.collect()
                
                # Return failure with detailed error information
                return {"success": False, **result}
            
            # This code should be unreachable - kept for safety
            # CRITICAL: Force garbage collection after each evaluation to free memory
            gc.collect()
            
            return {"success": True, "error": "Unexpected evaluation path"}
        
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            
            # Detect memory-limit errors in outer exception handler
            is_memory_limit = (
                isinstance(e, MemoryError) or
                'memoryerror' in error_msg.lower() or
                'BrokenProcessPool' in error_msg
            )
            
            if self.verbose:
                print(f"[PersistentEvaluator] Error during evaluation: {error_msg}")
                print(f"[PersistentEvaluator] Traceback: {traceback.format_exc()}")
            
            # Force garbage collection on error
            gc.collect()
            
            # Try to restart the pool after a major error
            try:
                if self.verbose:
                    print(f"[PersistentEvaluator] Attempting pool restart after error...")
                self._restart_pool()
            except Exception as restart_err:
                if self.verbose:
                    print(f"[PersistentEvaluator] Failed to restart pool: {restart_err}")
            
            attempt_status = (
                True if submitted_count > 0
                else False if planned_instance_count is not None
                else None
            )
            return {
                "success": False,
                "error": error_msg,
                "traceback": traceback.format_exc(),
                "is_memory_limit": is_memory_limit,
                "memory_limit_mb": getattr(self, 'memory_limit_mb', 0),
                "total_attempted": (
                    submitted_count if attempt_status is not None else None
                ),
                "planned_instances": planned_instance_count,
                "submitted_instances": (
                    submitted_count if attempt_status is not None else None
                ),
                "observed_instances": (
                    observed_count if attempt_status is not None else None
                ),
                "evaluation_attempted": attempt_status,
                "evaluation_state": (
                    "completed_with_evaluator_error"
                    if attempt_status is not None
                    else "attempt_status_unknown"
                ),
            }
    
    # ============================================================================
    # TEST SET EVALUATION
    # ============================================================================
    
    def _get_test_n_instances(self) -> int:
        """Get the number of test instances to generate.
        
        Returns the user-specified test_set_n_instances if set,
        otherwise returns the training set size for the current problem type.
        """
        # Check if user specified a custom test set size
        test_n = getattr(self.config, 'test_set_n_instances', None)
        if test_n is not None:
            n_instances = test_n
        else:
            # Otherwise use the same size as training set
            problem_type = self.config.problem_type
            if problem_type == "FSS":
                n_instances = self.config.fss_n_instances
            elif problem_type == "CVRP":
                n_instances = self.config.cvrp_n_instances
            elif problem_type == "CVRPTW":
                n_instances = self.config.cvrptw_n_instances
            elif problem_type == "QAP":
                n_instances = self.config.qap_n_instances
            else:
                raise ValueError(f"Unknown problem_type: {problem_type}")

        if isinstance(n_instances, bool) or not isinstance(
            n_instances, (int, np.integer)
        ):
            raise ValueError(
                "test_set_n_instances must be a positive integer "
                f"(got {n_instances!r})"
            )
        n_instances = int(n_instances)
        if n_instances <= 0:
            raise ValueError(
                "test_set_n_instances must be greater than zero "
                f"(got {n_instances})"
            )
        return n_instances
    
    def _get_test_seed(self) -> int:
        """Get the random seed for test set generation."""
        return getattr(self.config, 'test_set_seed', 42)
    
    def _generate_test_fss_instances(self):
        """Generate test FSS instances with test seed"""
        n_instances = self._get_test_n_instances()
        seed = self._get_test_seed()
        
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {n_instances} TEST FSS instances (seed={seed})...")
        
        rng = np.random.RandomState(seed)
        self.test_fss_instances_cache = []
        
        for _ in range(n_instances):
            # Matching LLM4AD: [min, max) exclusive upper bound
            processing_times = rng.randint(
                self.config.fss_processing_min,
                self.config.fss_processing_max,
                size=(self.config.fss_n_jobs, self.config.fss_n_machines)
            ).astype(float)
            
            instance = FSSInstance(
                processing_times=processing_times,
                n_jobs=self.config.fss_n_jobs,
                n_machines=self.config.fss_n_machines
            )
            self.test_fss_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] TEST FSS instances cached")
    
    def _generate_test_cvrp_instances(self):
        """Generate test CVRP instances with test seed"""
        n_instances = self._get_test_n_instances()
        seed = self._get_test_seed()
        
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {n_instances} TEST CVRP instances (seed={seed})...")
        
        rng = np.random.RandomState(seed)
        self.test_cvrp_instances_cache = []
        
        for _ in range(n_instances):
            n_cities = self.config.cvrp_n_customers + 1
            coordinates = rng.uniform(
                self.config.cvrp_coord_min,
                self.config.cvrp_coord_max,
                size=(n_cities, 2)
            )
            demands = rng.randint(
                self.config.cvrp_demand_min,
                self.config.cvrp_demand_max + 1,
                size=n_cities
            )
            demands[0] = 0
            
            instance = CVRPInstance(
                coordinates=coordinates,
                demands=demands,
                capacity=self.config.cvrp_capacity
            )
            
            self.test_cvrp_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] TEST CVRP instances cached")
    
    def _generate_test_cvrptw_instances(self):
        """Generate test CVRPTW instances with test seed"""
        n_instances = self._get_test_n_instances()
        seed = self._get_test_seed()
        
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {n_instances} TEST CVRPTW instances (seed={seed})...")
        
        rng = np.random.RandomState(seed)
        self.test_cvrptw_instances_cache = []
        
        for _ in range(n_instances):
            n_customers = self.config.cvrptw_n_customers
            n_nodes = n_customers + 1
            
            depot_coords = tuple(rng.uniform(
                self.config.cvrptw_coord_min,
                self.config.cvrptw_coord_max,
                size=2
            ))
            customer_coords = [
                tuple(rng.uniform(
                    self.config.cvrptw_coord_min,
                    self.config.cvrptw_coord_max,
                    size=2
                ))
                for _ in range(n_customers)
            ]
            customer_demands = rng.randint(
                self.config.cvrptw_demand_min,
                self.config.cvrptw_demand_max,
                size=n_customers
            ).tolist()
            
            all_coords = np.array([depot_coords] + customer_coords)
            distance_matrix = np.linalg.norm(
                all_coords[:, np.newaxis] - all_coords, axis=2
            )
            
            service_times = np.zeros(n_nodes)
            service_times[1:] = rng.uniform(
                self.config.cvrptw_service_time_min,
                self.config.cvrptw_service_time_max,
                size=n_customers
            )
            
            time_windows = np.zeros((n_nodes, 2))
            time_windows[0] = [0.0, self.config.cvrptw_max_time]
            
            # Matching LLM4AD time window formula
            d0i = distance_matrix[0, 1:]  # Distances from depot to customers
            node_lengthTW = rng.uniform(
                self.config.cvrptw_time_window_length_min,
                self.config.cvrptw_time_window_length_max,
                size=n_customers
            )
            max_time = self.config.cvrptw_max_time
            node_service_times = service_times[1:]
            ei = rng.rand(n_customers) * (((max_time - node_service_times - node_lengthTW) / d0i - 1) - 1) + 1
            node_earlyTW = ei * d0i
            node_lateTW = node_earlyTW + node_lengthTW
            time_windows[1:, 0] = node_earlyTW
            time_windows[1:, 1] = node_lateTW
            
            instance = CVRPTWInstance(
                depot_coords=depot_coords,
                customer_coords=customer_coords,
                demands=customer_demands,
                capacity=self.config.cvrptw_capacity,
                service_times=service_times,
                time_windows=time_windows,
                max_time=self.config.cvrptw_max_time
            )
            self.test_cvrptw_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] TEST CVRPTW instances cached")
    
    def _generate_test_qap_instances(self):
        """Generate test QAP instances with test seed"""
        n_instances = self._get_test_n_instances()
        seed = self._get_test_seed()
        
        if self.verbose:
            print(f"[PersistentEvaluator] Generating {n_instances} TEST QAP instances (seed={seed})...")
        
        rng = np.random.RandomState(seed)
        self.test_qap_instances_cache = []
        
        for _ in range(n_instances):
            n = self.config.qap_n_facilities
            
            flow_matrix = rng.randint(
                self.config.qap_matrix_min,
                self.config.qap_matrix_max + 1,
                size=(n, n)
            )
            flow_matrix = (flow_matrix + flow_matrix.T) // 2
            np.fill_diagonal(flow_matrix, 0)
            
            distance_matrix = rng.randint(
                self.config.qap_matrix_min,
                self.config.qap_matrix_max + 1,
                size=(n, n)
            )
            distance_matrix = (distance_matrix + distance_matrix.T) // 2
            np.fill_diagonal(distance_matrix, 0)
            
            instance = QAPInstance(
                flow_matrix=flow_matrix.astype(float),
                distance_matrix=distance_matrix.astype(float),
                n_facilities=n
            )
            self.test_qap_instances_cache.append(instance)
        
        if self.verbose:
            print(f"[PersistentEvaluator] TEST QAP instances cached")
    
    def _legacy_evaluate_test_set(self, code_str: str) -> Dict[str, Any]:
        """Legacy cache-swapping test evaluator retained for checkpoint archaeology.
        
        Generates test instances with a different seed than training
        and evaluates the provided algorithm code on them.
        
        Args:
            code_str: Python source code of the algorithm to evaluate
            
        Returns:
            Dict with evaluation results including:
            - success: bool
            - test_fitness: float (average cost)
            - test_avg: float
            - test_std: float
            - test_instances: int (number of successful instances)
            - test_n_instances: int (total instances)
            - test_seed: int
            - per_instance: List of candidate instance results
            - error: str (if failed)
        """
        problem_type = self.config.problem_type
        test_seed = self._get_test_seed()
        training_seed = getattr(self.config, 'training_seed', 2024)
        test_n_instances = 0

        def _global_test_failure(error: str, traceback_text: str = None) -> Dict[str, Any]:
            """Return an explicit failure record for every locked test instance."""
            instance_errors = {
                idx: {
                    'error': (
                        "Instance not evaluated because the test evaluation failed "
                        f"globally: {error}"
                    ),
                    'traceback': traceback_text,
                    'scope': 'test_evaluation',
                }
                for idx in range(test_n_instances)
            }
            return {
                'success': False,
                'test_fitness': None,
                'test_avg': None,
                'test_std': None,
                'test_min': None,
                'test_max': None,
                'test_instances': 0,
                'test_n_instances': test_n_instances,
                'test_seed': test_seed,
                'is_test_evaluation': True,
                'instances': 0,
                'total_attempted': test_n_instances,
                'per_instance': [None] * test_n_instances,
                'instance_errors': instance_errors,
                'error': error,
            }

        try:
            test_n_instances = self._get_test_n_instances()
        except Exception as exc:
            return _global_test_failure(
                f"Invalid test-set configuration: {type(exc).__name__}: {exc}",
                traceback.format_exc(),
            )

        # A held-out evaluation is invalid if it regenerates the training set.
        if test_seed == training_seed:
            return _global_test_failure(
                f"Test seed ({test_seed}) must differ from training seed "
                f"({training_seed})"
            )

        # Generate test instances if not already cached. Instance-generation
        # failures are persisted just like solver failures instead of escaping
        # without a test outcome.
        cache_specs = {
            "FSS": ("test_fss_instances_cache", self._generate_test_fss_instances),
            "CVRP": ("test_cvrp_instances_cache", self._generate_test_cvrp_instances),
            "CVRPTW": (
                "test_cvrptw_instances_cache",
                self._generate_test_cvrptw_instances,
            ),
            "QAP": ("test_qap_instances_cache", self._generate_test_qap_instances),
        }
        cache_spec = cache_specs.get(problem_type)
        if cache_spec is None:
            return _global_test_failure(f"Unknown problem_type: {problem_type}")
        test_cache_attr, test_generator = cache_spec

        try:
            if getattr(self, test_cache_attr) is None:
                test_generator()
            test_cache = getattr(self, test_cache_attr)
            cached_count = len(test_cache) if test_cache is not None else 0
            if cached_count != test_n_instances:
                setattr(self, test_cache_attr, None)
                return _global_test_failure(
                    "Test instance generation produced an incomplete cache: "
                    f"expected {test_n_instances}, got {cached_count}"
                )
        except Exception as exc:
            # A generator fills its cache incrementally. Never allow a partial
            # cache left by an exception to be reused by a later call.
            setattr(self, test_cache_attr, None)
            return _global_test_failure(
                f"Test instance generation failed: {type(exc).__name__}: {exc}",
                traceback.format_exc(),
            )
        
        # Temporarily swap caches to use test instances
        original_caches = {}
        
        if problem_type == "FSS":
            original_caches['fss'] = self.fss_instances_cache
            self.fss_instances_cache = self.test_fss_instances_cache
        elif problem_type == "CVRP":
            original_caches['cvrp'] = self.cvrp_instances_cache
            self.cvrp_instances_cache = self.test_cvrp_instances_cache
        elif problem_type == "CVRPTW":
            original_caches['cvrptw'] = self.cvrptw_instances_cache
            self.cvrptw_instances_cache = self.test_cvrptw_instances_cache
        elif problem_type == "QAP":
            original_caches['qap'] = self.qap_instances_cache
            self.qap_instances_cache = self.test_qap_instances_cache
        
        # --- Strict failure policy (matches training) ---
        # Test evaluation now uses the same all-or-nothing rule and the same
        # per-instance timeout as training. Any failed instance => failure.
        # Rationale: removes the train/test asymmetry; reviewer-defensible.
        try:
            # Run evaluation with test instances (same timeouts as training)
            results = self.evaluate(code_str)

            # Add test-specific metadata
            results['test_seed'] = test_seed
            results['test_n_instances'] = test_n_instances
            results['is_test_evaluation'] = True

            # A successful held-out result must cover every locked instance and
            # contain a finite objective. Treat malformed/partial success
            # payloads as failures instead of silently reporting a smaller set.
            if results.get('success'):
                per_instance = list(results.get('per_instance') or [])
                invalid_success_reasons = []
                if int(results.get('instances', 0) or 0) != test_n_instances:
                    invalid_success_reasons.append(
                        f"instances={results.get('instances')!r}"
                    )
                if int(results.get('total_attempted', 0) or 0) != test_n_instances:
                    invalid_success_reasons.append(
                        f"total_attempted={results.get('total_attempted')!r}"
                    )
                if len(per_instance) != test_n_instances:
                    invalid_success_reasons.append(
                        f"per_instance length={len(per_instance)}"
                    )
                elif any(value is None for value in per_instance):
                    invalid_success_reasons.append("per_instance contains failures")
                try:
                    objective_value = float(results.get('objective_value'))
                    if not np.isfinite(objective_value):
                        raise ValueError("objective is not finite")
                except (TypeError, ValueError):
                    invalid_success_reasons.append(
                        f"objective_value={results.get('objective_value')!r}"
                    )

                if invalid_success_reasons:
                    results['success'] = False
                    results['error'] = (
                        "Invalid successful test-evaluation payload; expected "
                        f"complete results for {test_n_instances} instances ("
                        + ", ".join(invalid_success_reasons)
                        + ")"
                    )

            if results.get('success'):
                # All instances passed — copy objective_value/stats into test_* fields.
                results['test_fitness'] = results.get('objective_value')
                results['test_avg'] = results.get('avg')
                results['test_std'] = results.get('std')
                results['test_min'] = results.get('min')
                results['test_max'] = results.get('max')
                results['test_instances'] = results.get('instances', 0)
            else:
                # Any failed instance makes the locked test evaluation fail.
                # Preserve a reason for every failed/not-evaluated test instance
                # so downstream summaries never reduce failure to a missing mean.
                results['test_fitness'] = None
                results['test_avg'] = None
                results['test_std'] = None
                results['test_min'] = None
                results['test_max'] = None
                results['test_instances'] = int(results.get('instances', 0) or 0)

                per_instance = list(results.get('per_instance') or [])
                if len(per_instance) < test_n_instances:
                    per_instance.extend([None] * (test_n_instances - len(per_instance)))
                elif len(per_instance) > test_n_instances:
                    per_instance = per_instance[:test_n_instances]
                results['per_instance'] = per_instance

                instance_errors = dict(results.get('instance_errors') or {})
                global_error = results.get('error', 'Unknown test evaluation failure')
                for idx, value in enumerate(per_instance):
                    if value is None and idx not in instance_errors:
                        instance_errors[idx] = {
                            'error': global_error,
                            'traceback': results.get('traceback'),
                            'scope': 'test_instance',
                        }
                results['instance_errors'] = instance_errors

            return results

        except Exception as exc:
            return _global_test_failure(
                f"Test evaluation failed: {type(exc).__name__}: {exc}",
                traceback.format_exc(),
            )

        finally:
            # Restore original caches
            if problem_type == "FSS":
                self.fss_instances_cache = original_caches.get('fss')
            elif problem_type == "CVRP":
                self.cvrp_instances_cache = original_caches.get('cvrp')
            elif problem_type == "CVRPTW":
                self.cvrptw_instances_cache = original_caches.get('cvrptw')
            elif problem_type == "QAP":
                self.qap_instances_cache = original_caches.get('qap')

    # ========================================================================
    # VALIDATION / LOCKED-TEST PROTOCOL
    # ========================================================================

    def _get_training_n_instances(self) -> int:
        count_fields = {
            "FSS": "fss_n_instances",
            "CVRP": "cvrp_n_instances",
            "CVRPTW": "cvrptw_n_instances",
            "QAP": "qap_n_instances",
        }
        return int(getattr(
            self.config, count_fields[self.config.problem_type]
        ))

    def _get_split_n_instances(self, split: str) -> int:
        split = str(split).lower()
        if split == "training":
            value = self._get_training_n_instances()
            field_name = "problem training instance count"
        elif split == "validation":
            value = getattr(self.config, "validation_set_n_instances", 100)
            field_name = "validation_set_n_instances"
        elif split == "test":
            value = getattr(self.config, "test_set_n_instances", None)
            if value is None:
                value = self._get_training_n_instances()
            field_name = "test_set_n_instances"
        else:
            raise ValueError(
                f"Unknown split {split!r}; expected training, validation, or test"
            )
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{field_name} must be a positive integer (got {value!r})")
        value = int(value)
        if value <= 0:
            raise ValueError(f"{field_name} must be greater than zero (got {value})")
        return value

    def _get_split_seed(self, split: str) -> int:
        split = str(split).lower()
        fields = {
            "training": ("training_seed", 2024),
            "validation": ("validation_set_seed", 2025),
            "test": ("test_set_seed", 42),
        }
        if split not in fields:
            raise ValueError(
                f"Unknown split {split!r}; expected training, validation, or test"
            )
        field_name, default = fields[split]
        value = getattr(self.config, field_name, default)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{field_name} must be an integer (got {value!r})")
        return int(value)

    def _validate_split_seeds(self) -> None:
        # A disabled validation split has no instances, so its seed is inert and
        # is excluded from the distinctness requirement.  This mirrors the same
        # rule in ATLAS_config.validate(); the two layers must agree or a config
        # accepted at startup would fail later at instance-generation time.
        splits = ["training", "test"]
        if getattr(self.config, "validation_selection_enabled", True):
            splits.insert(1, "validation")
        seeds = {split: self._get_split_seed(split) for split in splits}
        if len(set(seeds.values())) != len(seeds):
            raise ValueError(
                f"{', '.join(f'{s}_seed' for s in splits)} must be "
                f"pairwise distinct (got {seeds})"
            )

    def _split_cache_attribute(self, split: str) -> str:
        split = str(split).lower()
        problem_suffix = {
            "FSS": "fss",
            "CVRP": "cvrp",
            "CVRPTW": "cvrptw",
            "QAP": "qap",
        }[self.config.problem_type]
        if split == "training":
            return f"{problem_suffix}_instances_cache"
        if split in {"validation", "test"}:
            return f"{split}_{problem_suffix}_instances_cache"
        raise ValueError(
            f"Unknown split {split!r}; expected training, validation, or test"
        )

    def _generate_heldout_instances(self, split: str) -> list:
        """Generate validation/test data without mutating NumPy's global RNG."""

        split = str(split).lower()
        if split not in {"validation", "test"}:
            raise ValueError("Only validation and test are held-out splits")
        self._validate_split_seeds()
        n_instances = self._get_split_n_instances(split)
        seed = self._get_split_seed(split)
        rng = np.random.RandomState(seed)
        instances = []

        if self.verbose:
            print(
                f"[PersistentEvaluator] Generating {n_instances} "
                f"{split.upper()} {self.config.problem_type} instances (seed={seed})..."
            )

        for _ in range(n_instances):
            if self.config.problem_type == "FSS":
                processing_times = rng.randint(
                    self.config.fss_processing_min,
                    self.config.fss_processing_max,
                    size=(self.config.fss_n_jobs, self.config.fss_n_machines),
                ).astype(float)
                instance = FSSInstance(
                    processing_times=processing_times,
                    n_jobs=self.config.fss_n_jobs,
                    n_machines=self.config.fss_n_machines,
                )

            elif self.config.problem_type == "CVRP":
                n_cities = self.config.cvrp_n_customers + 1
                coordinates = rng.uniform(
                    self.config.cvrp_coord_min,
                    self.config.cvrp_coord_max,
                    size=(n_cities, 2),
                )
                demands = rng.randint(
                    self.config.cvrp_demand_min,
                    self.config.cvrp_demand_max + 1,
                    size=n_cities,
                )
                demands[0] = 0
                instance = CVRPInstance(
                    coordinates=coordinates,
                    demands=demands,
                    capacity=self.config.cvrp_capacity,
                )

            elif self.config.problem_type == "CVRPTW":
                n_customers = self.config.cvrptw_n_customers
                n_nodes = n_customers + 1
                depot_coords = tuple(rng.uniform(
                    self.config.cvrptw_coord_min,
                    self.config.cvrptw_coord_max,
                    size=2,
                ))
                customer_coords = [
                    tuple(rng.uniform(
                        self.config.cvrptw_coord_min,
                        self.config.cvrptw_coord_max,
                        size=2,
                    ))
                    for _ in range(n_customers)
                ]
                customer_demands = rng.randint(
                    self.config.cvrptw_demand_min,
                    self.config.cvrptw_demand_max,
                    size=n_customers,
                ).tolist()
                all_coords = np.asarray([depot_coords] + customer_coords)
                distance_matrix = np.linalg.norm(
                    all_coords[:, np.newaxis] - all_coords,
                    axis=2,
                )
                service_times = np.zeros(n_nodes)
                service_times[1:] = rng.uniform(
                    self.config.cvrptw_service_time_min,
                    self.config.cvrptw_service_time_max,
                    size=n_customers,
                )
                time_windows = np.zeros((n_nodes, 2))
                time_windows[0] = [0.0, self.config.cvrptw_max_time]
                d0i = distance_matrix[0, 1:]
                node_length_tw = rng.uniform(
                    self.config.cvrptw_time_window_length_min,
                    self.config.cvrptw_time_window_length_max,
                    size=n_customers,
                )
                max_time = self.config.cvrptw_max_time
                node_service_times = service_times[1:]
                ei = rng.rand(n_customers) * (
                    ((max_time - node_service_times - node_length_tw) / d0i - 1) - 1
                ) + 1
                node_early_tw = ei * d0i
                time_windows[1:, 0] = node_early_tw
                time_windows[1:, 1] = node_early_tw + node_length_tw
                instance = CVRPTWInstance(
                    depot_coords=depot_coords,
                    customer_coords=customer_coords,
                    demands=customer_demands,
                    capacity=self.config.cvrptw_capacity,
                    service_times=service_times,
                    time_windows=time_windows,
                    max_time=self.config.cvrptw_max_time,
                )

            elif self.config.problem_type == "QAP":
                n = self.config.qap_n_facilities
                flow_matrix = rng.randint(
                    self.config.qap_matrix_min,
                    self.config.qap_matrix_max + 1,
                    size=(n, n),
                )
                flow_matrix = (flow_matrix + flow_matrix.T) // 2
                np.fill_diagonal(flow_matrix, 0)
                distance_matrix = rng.randint(
                    self.config.qap_matrix_min,
                    self.config.qap_matrix_max + 1,
                    size=(n, n),
                )
                distance_matrix = (distance_matrix + distance_matrix.T) // 2
                np.fill_diagonal(distance_matrix, 0)
                instance = QAPInstance(
                    flow_matrix=flow_matrix.astype(float),
                    distance_matrix=distance_matrix.astype(float),
                    n_facilities=n,
                )
            else:
                raise ValueError(f"Unknown problem_type: {self.config.problem_type}")

            instances.append(instance)

        cache_attribute = self._split_cache_attribute(split)
        setattr(self, cache_attribute, instances)
        self._split_manifest_cache.pop(split, None)
        self._reference_objectives_cache.pop(split, None)
        return instances

    def _get_split_instances(self, split: str) -> list:
        split = str(split).lower()
        if split in {"validation", "test"}:
            self._validate_split_seeds()
        cache_attribute = self._split_cache_attribute(split)
        instances = getattr(self, cache_attribute)
        expected = self._get_split_n_instances(split)
        if instances is None:
            if split == "training":
                raise RuntimeError("Training instances have not been initialized")
            instances = self._generate_heldout_instances(split)
        if len(instances) != expected:
            if split != "training":
                setattr(self, cache_attribute, None)
            raise RuntimeError(
                f"{split} cache has {len(instances)} instances; expected {expected}"
            )
        return instances

    def get_reference_objectives(self, split: str) -> list[float]:
        """Return fixed built-in reference objectives in manifest order."""

        split = str(split).lower()
        if split not in self._reference_objectives_cache:
            instances = self._get_split_instances(split)
            self._reference_objectives_cache[split] = [
                _deterministic_reference_objective(
                    self.config.problem_type, instance
                )
                for instance in instances
            ]
        return list(self._reference_objectives_cache[split])

    def _generator_manifest(self) -> Dict[str, Any]:
        """Describe every parameter that determines generated instances."""

        problem_type = self.config.problem_type
        if problem_type == "FSS":
            parameters = {
                "n_jobs": int(self.config.fss_n_jobs),
                "n_machines": int(self.config.fss_n_machines),
                "processing_min": int(self.config.fss_processing_min),
                "processing_max": int(self.config.fss_processing_max),
                "processing_interval": "[min,max)",
            }
            name = "random_permutation_flow_shop"
        elif problem_type == "CVRP":
            parameters = {
                "n_customers": int(self.config.cvrp_n_customers),
                "coord_min": float(self.config.cvrp_coord_min),
                "coord_max": float(self.config.cvrp_coord_max),
                "coordinate_interval": "[min,max)",
                "demand_min": int(self.config.cvrp_demand_min),
                "demand_max": int(self.config.cvrp_demand_max),
                "demand_interval": "[min,max]",
                "capacity": int(self.config.cvrp_capacity),
            }
            name = "random_euclidean_cvrp"
        elif problem_type == "CVRPTW":
            parameters = {
                "n_customers": int(self.config.cvrptw_n_customers),
                "coord_min": float(self.config.cvrptw_coord_min),
                "coord_max": float(self.config.cvrptw_coord_max),
                "coordinate_interval": "[min,max)",
                "demand_min": int(self.config.cvrptw_demand_min),
                "demand_max": int(self.config.cvrptw_demand_max),
                "demand_interval": "[min,max)",
                "capacity": int(self.config.cvrptw_capacity),
                "service_time_min": float(
                    self.config.cvrptw_service_time_min
                ),
                "service_time_max": float(
                    self.config.cvrptw_service_time_max
                ),
                "service_time_interval": "[min,max)",
                "time_window_length_min": float(
                    self.config.cvrptw_time_window_length_min
                ),
                "time_window_length_max": float(
                    self.config.cvrptw_time_window_length_max
                ),
                "time_window_length_interval": "[min,max)",
                "max_time": float(self.config.cvrptw_max_time),
                "time_window_formula": "LLM4AD-compatible depot-distance formula",
            }
            name = "random_euclidean_cvrptw"
        elif problem_type == "QAP":
            parameters = {
                "n_facilities": int(self.config.qap_n_facilities),
                "matrix_min": int(self.config.qap_matrix_min),
                "matrix_max": int(self.config.qap_matrix_max),
                "matrix_interval": "[min,max]",
                "symmetric": True,
                "zero_diagonal": True,
                "symmetrization": "integer_floor_average",
            }
            name = "random_symmetric_qap"
        else:
            raise ValueError(f"Unknown problem_type: {problem_type}")
        return {
            "name": name,
            "rng": "numpy.random.RandomState(MT19937)",
            "parameters": parameters,
        }

    def _reference_manifest(self) -> Dict[str, Any]:
        definitions = {
            "FSS": {
                "heuristic": "NEH insertion heuristic",
                "implementation_id": "atlas.reference.fss.neh_insertion",
                "implementation_entry_point": "_neh_fss_reference",
            },
            "CVRP": {
                "heuristic": "parallel Clarke-Wright savings heuristic",
                "implementation_id": (
                    "atlas.reference.cvrp.parallel_clarke_wright"
                ),
                "implementation_entry_point": (
                    "_clarke_wright_cvrp_reference"
                ),
            },
            "CVRPTW": {
                "heuristic": (
                    "earliest-due-date seed with deterministic cheapest "
                    "time-window-feasible insertion"
                ),
                "implementation_id": (
                    "atlas.reference.cvrptw.edd_cheapest_insertion"
                ),
                "implementation_entry_point": (
                    "_cheapest_insertion_cvrptw_reference"
                ),
            },
            "QAP": {
                "heuristic": (
                    "total-flow/central-location greedy assignment with "
                    "deterministic bounded pair-swap descent (at most n swaps)"
                ),
                "implementation_id": (
                    "atlas.reference.qap.greedy_bounded_pair_swap"
                ),
                "implementation_entry_point": (
                    "_greedy_local_search_qap_reference"
                ),
            },
        }
        definition = definitions[self.config.problem_type]
        implementation_identity = {
            "id": definition["implementation_id"],
            "version": 1,
            "dispatcher": "_deterministic_reference_objective",
            "entry_point": definition["implementation_entry_point"],
        }
        return {
            "name": "deterministic_problem_reference",
            "heuristic": definition["heuristic"],
            "implementation": {
                **implementation_identity,
                "identity_sha256": _canonical_sha256(
                    implementation_identity
                ),
            },
            "candidate_independent": True,
            "deterministic": True,
            "interpretation": "normalization anchor; not a proven optimum",
        }

    def _split_overlap_verification(self, current_split: str) -> Dict[str, Any]:
        """Verify materialized splits without generating a locked split early."""

        split_order = ("training", "validation", "test")
        materialized_splits = []
        for split_name in split_order:
            cache = getattr(self, self._split_cache_attribute(split_name))
            if cache is not None:
                materialized_splits.append(split_name)
        if current_split not in materialized_splits:
            materialized_splits.append(current_split)
        materialized_splits.sort(key=split_order.index)
        ordered_hashes = {}
        split_hashes = {}
        for split_name in materialized_splits:
            ordered_hashes[split_name] = [
                _instance_sha256(self.config.problem_type, instance)
                for instance in self._get_split_instances(split_name)
            ]
            split_hashes[split_name] = set(ordered_hashes[split_name])
        within_split = []
        all_unique_within_splits = True
        for split_name in materialized_splits:
            counts = {}
            for digest in ordered_hashes[split_name]:
                counts[digest] = counts.get(digest, 0) + 1
            duplicate_hashes = sorted(
                digest for digest, count in counts.items() if count > 1
            )
            duplicate_instances = sum(
                count - 1 for count in counts.values() if count > 1
            )
            within_split.append({
                "split": split_name,
                "duplicate_instance_count": duplicate_instances,
                "duplicate_sha256": duplicate_hashes,
            })
            all_unique_within_splits = (
                all_unique_within_splits and duplicate_instances == 0
            )
        pairs = []
        all_disjoint = True
        for left, right in (
            ("training", "validation"),
            ("training", "test"),
            ("validation", "test"),
        ):
            if left not in split_hashes or right not in split_hashes:
                pairs.append({
                    "split_a": left,
                    "split_b": right,
                    "status": "pending",
                    "overlap_count": None,
                    "overlapping_sha256": None,
                })
                continue
            overlap = sorted(split_hashes[left] & split_hashes[right])
            pairs.append({
                "split_a": left,
                "split_b": right,
                "status": "checked",
                "overlap_count": len(overlap),
                "overlapping_sha256": overlap,
            })
            all_disjoint = all_disjoint and not overlap
        all_splits_materialized = len(materialized_splits) == len(split_order)
        report = {
            "method": "exact SHA-256 equality of canonical instance payloads",
            "checked_splits": materialized_splits,
            "pending_splits": [
                split for split in split_order
                if split not in materialized_splits
            ],
            "all_checked_pairwise_disjoint": all_disjoint,
            "all_pairwise_disjoint": (
                all_disjoint if all_splits_materialized else None
            ),
            "all_unique_within_splits": all_unique_within_splits,
            "within_split": within_split,
            "pairs": pairs,
        }
        if not all_disjoint or not all_unique_within_splits:
            raise RuntimeError(
                "Generated training/validation/test data contain identical "
                f"instances: {report}"
            )
        return report

    def get_split_manifest(self, split: str) -> Dict[str, Any]:
        """Return the bound instance, reference, and execution manifest."""

        split = str(split).lower()
        if split not in self._split_manifest_cache:
            instances = self._get_split_instances(split)
            base_seed = int(getattr(self.config, "evaluation_random_seed", 0))
            entries = []
            for index, instance in enumerate(instances):
                digest = _instance_sha256(self.config.problem_type, instance)
                entries.append({
                    "index": index,
                    "instance_id": (
                        f"{self.config.problem_type.lower()}:{split}:"
                        f"{index:06d}:{digest}"
                    ),
                    "hash": digest,
                    "sha256": digest,
                    "execution_seed": derive_execution_seed(
                        base_seed, split, index
                    ),
                })
            instance_manifest = {
                "schema_version": 1,
                "problem_type": self.config.problem_type,
                "split": split,
                "n_instances": len(instances),
                "seed": self._get_split_seed(split),
                "generator": self._generator_manifest(),
                "instances": [
                    {
                        "index": entry["index"],
                        "instance_id": entry["instance_id"],
                        "sha256": entry["sha256"],
                    }
                    for entry in entries
                ],
            }
            instance_manifest_sha256 = _canonical_sha256(instance_manifest)
            reference_definition = self._reference_manifest()
            reference_objectives = [
                float(value) for value in self.get_reference_objectives(split)
            ]
            normalization_binding = {
                "schema_version": 1,
                "instance_manifest_sha256": instance_manifest_sha256,
                "reference_definition": reference_definition,
                "reference_objectives": reference_objectives,
            }
            normalization_binding_sha256 = _canonical_sha256(
                normalization_binding
            )
            manifest_core = {
                "schema_version": 2,
                "problem_type": self.config.problem_type,
                "split": split,
                "n_instances": len(instances),
                "seed": self._get_split_seed(split),
                "evaluation_random_seed": base_seed,
                "generator": self._generator_manifest(),
                "instance_manifest": instance_manifest,
                "instance_manifest_sha256": instance_manifest_sha256,
                "reference_definition": reference_definition,
                "reference_objectives": reference_objectives,
                "normalization_binding_sha256": (
                    normalization_binding_sha256
                ),
                "split_overlap_verification": (
                    self._split_overlap_verification(split)
                ),
                "instances": entries,
            }
            manifest_digest = _canonical_sha256(manifest_core)
            self._split_manifest_cache[split] = {
                **manifest_core,
                "manifest_sha256": manifest_digest,
            }
        # JSON round-trip prevents callers from mutating the cached manifest.
        return json.loads(json.dumps(self._split_manifest_cache[split]))

    def _global_split_failure(
        self,
        split: str,
        error: str,
        n_instances: int,
        traceback_text: Optional[str] = None,
        *,
        scope: str = "heldout_evaluation",
    ) -> Dict[str, Any]:
        seed = None
        try:
            seed = self._get_split_seed(split)
        except Exception:
            pass
        base_seed = int(getattr(self.config, "evaluation_random_seed", 0))
        failure_type = _classify_failure(
            error,
            traceback_text,
            scope="instance_generation" if scope == "instance_generation" else None,
        )
        generation_failure = scope == "instance_generation"
        evaluation_attempted = False if generation_failure else None
        evaluation_state = (
            "not_attempted" if generation_failure else "attempt_status_unknown"
        )
        instance_errors = {
            index: {
                "error": error,
                "traceback": traceback_text,
                "scope": scope,
                "failure_type": failure_type,
                "runtime_s": None,
                "execution_seed": derive_execution_seed(
                    base_seed, split, index
                ),
            }
            for index in range(n_instances)
        }
        submitted_instances = 0 if generation_failure else None
        observed_instances = 0 if generation_failure else None
        result = {
            "success": False,
            "split": split,
            "instances": 0,
            "total_attempted": submitted_instances,
            "planned_instances": n_instances,
            "submitted_instances": submitted_instances,
            "observed_instances": observed_instances,
            "evaluation_attempted": evaluation_attempted,
            "evaluation_state": evaluation_state,
            "per_instance": [None] * n_instances,
            "per_instance_runtime_s": [None] * n_instances,
            "per_instance_records": [
                {
                    "instance_index": index,
                    "observed": False,
                    "success": False,
                    "constraint_valid": None,
                    "objective": None,
                    "runtime_s": None,
                    "execution_seed": derive_execution_seed(
                        base_seed, split, index
                    ),
                    "failure_type": failure_type,
                    "error": error,
                }
                for index in range(n_instances)
            ],
            "instance_errors": instance_errors,
            "error": error,
            f"{split}_fitness": None,
            f"{split}_avg": None,
            f"{split}_std": None,
            f"{split}_min": None,
            f"{split}_max": None,
            f"{split}_instances": 0,
            f"{split}_n_instances": n_instances,
            f"{split}_seed": seed,
            f"is_{split}_evaluation": True,
        }
        return result

    def _evaluate_heldout_set(self, code_str: str, split: str) -> Dict[str, Any]:
        split = str(split).lower()
        if split not in {"validation", "test"}:
            raise ValueError("Held-out evaluation requires validation or test split")
        try:
            n_instances = self._get_split_n_instances(split)
        except Exception as exc:
            return self._global_split_failure(
                split,
                f"Invalid {split}-set configuration: {type(exc).__name__}: {exc}",
                0,
                traceback.format_exc(),
                scope="instance_generation",
            )
        try:
            instances = self._get_split_instances(split)
            manifest = self.get_split_manifest(split)
            references = self.get_reference_objectives(split)
        except Exception as exc:
            return self._global_split_failure(
                split,
                f"{split.capitalize()} instance generation failed: "
                f"{type(exc).__name__}: {exc}",
                n_instances,
                traceback.format_exc(),
                scope="instance_generation",
            )

        try:
            result = self.evaluate(
                code_str,
                _instances=instances,
                _split=split,
            )
        except Exception as exc:
            return self._global_split_failure(
                split,
                f"{split.capitalize()} evaluation failed: "
                f"{type(exc).__name__}: {exc}",
                n_instances,
                traceback.format_exc(),
            )

        objectives = list(result.get("per_instance") or [])
        runtimes = list(result.get("per_instance_runtime_s") or [])
        records = list(result.get("per_instance_records") or [])
        instance_errors = dict(result.get("instance_errors") or {})
        objectives = (objectives + [None] * n_instances)[:n_instances]
        runtimes = (runtimes + [None] * n_instances)[:n_instances]

        invalid_reasons = []
        if int(result.get("instances", 0) or 0) != n_instances:
            invalid_reasons.append(f"instances={result.get('instances')!r}")
        if int(result.get("total_attempted", 0) or 0) != n_instances:
            invalid_reasons.append(
                f"total_attempted={result.get('total_attempted')!r}"
            )
        if len(records) != n_instances:
            invalid_reasons.append(f"per_instance_records length={len(records)}")
        if any(value is None for value in objectives):
            invalid_reasons.append("per_instance contains failures")
        if result.get("success"):
            try:
                objective_value = float(result.get("objective_value"))
                if not np.isfinite(objective_value):
                    raise ValueError("non-finite objective")
            except (TypeError, ValueError):
                invalid_reasons.append(
                    f"objective_value={result.get('objective_value')!r}"
                )

        if invalid_reasons:
            result["success"] = False
            existing_error = result.get("error")
            payload_error = (
                f"Incomplete {split} evaluation: " + ", ".join(invalid_reasons)
            )
            result["error"] = (
                f"{existing_error}\n{payload_error}" if existing_error
                else payload_error
            )

        # Ensure a record and an error reason exist for every failed slot.
        records_by_index = {
            int(record.get("instance_index", -1)): record
            for record in records
            if isinstance(record, dict)
        }
        normalized_records = []
        for index, objective in enumerate(objectives):
            record = records_by_index.get(index)
            if record is None:
                error_info = instance_errors.get(index, {})
                error_text = error_info.get("error") or result.get(
                    "error", "No result returned"
                )
                failure_type = error_info.get("failure_type") or _classify_failure(
                    error_text,
                    error_info.get("traceback"),
                )
                record = {
                    "instance_index": index,
                    "instance_id": manifest["instances"][index]["instance_id"],
                    "instance_sha256": manifest["instances"][index]["sha256"],
                    "observed": False,
                    "success": objective is not None,
                    "constraint_valid": None,
                    "objective": objective,
                    "runtime_s": runtimes[index],
                    "execution_seed": manifest["instances"][index]["execution_seed"],
                    "failure_type": None if objective is not None else failure_type,
                    "error": None if objective is not None else error_text,
                }
            else:
                record = dict(record)
                record.setdefault("observed", True)
                record["instance_id"] = manifest["instances"][index][
                    "instance_id"
                ]
                record["instance_sha256"] = manifest["instances"][index][
                    "sha256"
                ]
                record["execution_seed"] = manifest["instances"][index][
                    "execution_seed"
                ]
            normalized_records.append(record)
            if objective is None and index not in instance_errors:
                instance_errors[index] = {
                    "error": record.get("error") or result.get(
                        "error", "No result returned"
                    ),
                    "traceback": None,
                    "scope": f"{split}_instance",
                    "failure_type": record.get("failure_type") or "execution_error",
                    "runtime_s": runtimes[index],
                    "execution_seed": manifest["instances"][index]["execution_seed"],
                }

        evaluation_attempted = result.get("evaluation_attempted", True)
        evaluation_state = result.get("evaluation_state", "completed")
        raw_submitted = result.get(
            "submitted_instances", result.get("total_attempted")
        )
        submitted_instances = (
            None
            if evaluation_attempted is None or raw_submitted is None
            else int(raw_submitted)
        )
        observed_from_records = sum(
            record.get("observed") is True for record in normalized_records
        )
        raw_observed = result.get("observed_instances")
        observed_instances = (
            None
            if evaluation_attempted is None and raw_observed is None
            else int(
                observed_from_records if raw_observed is None else raw_observed
            )
        )
        result.update({
            "split": split,
            "per_instance": objectives,
            "per_instance_runtime_s": runtimes,
            "per_instance_records": normalized_records,
            "instance_errors": instance_errors,
            "planned_instances": n_instances,
            "submitted_instances": submitted_instances,
            "observed_instances": observed_instances,
            "evaluation_attempted": evaluation_attempted,
            "evaluation_state": evaluation_state,
            "split_manifest": manifest,
            "reference_objectives": references,
            "instance_manifest_sha256": manifest[
                "instance_manifest_sha256"
            ],
            "normalization_binding_sha256": manifest[
                "normalization_binding_sha256"
            ],
            f"{split}_seed": self._get_split_seed(split),
            f"{split}_n_instances": n_instances,
            f"is_{split}_evaluation": True,
        })
        if result.get("success"):
            result.update({
                f"{split}_fitness": result.get("objective_value"),
                f"{split}_avg": result.get("avg"),
                f"{split}_std": result.get("std"),
                f"{split}_min": result.get("min"),
                f"{split}_max": result.get("max"),
                f"{split}_instances": result.get("instances", 0),
            })
        else:
            result.update({
                f"{split}_fitness": None,
                f"{split}_avg": None,
                f"{split}_std": None,
                f"{split}_min": None,
                f"{split}_max": None,
                f"{split}_instances": int(result.get("instances", 0) or 0),
            })
        return result

    def evaluate_validation_set(self, code_str: str) -> Dict[str, Any]:
        """Evaluate one frozen candidate on the validation split."""

        return self._evaluate_heldout_set(code_str, "validation")

    def evaluate_test_set(self, code_str: str) -> Dict[str, Any]:
        """Evaluate one frozen validation-selected candidate on locked test."""

        return self._evaluate_heldout_set(code_str, "test")

    def cleanup(self):
        """Clean up the process pool and cached data when done.
        
        CRITICAL: Uses aggressive shutdown to kill any zombie threads/processes.
        """
        if self.executor is not None:
            try:
                # Use aggressive shutdown - don't wait, cancel all futures
                # This ensures zombie threads in worker processes are killed
                self.executor.shutdown(wait=False, cancel_futures=True)
                if self.verbose:
                    print("[PersistentEvaluator] Process pool shutdown initiated")
                
                # Force garbage collection
                gc.collect()
                
                # Small delay to allow OS cleanup
                time.sleep(0.2)
                
                if self.verbose:
                    print("[PersistentEvaluator] Process pool shut down successfully")
            except Exception as e:
                print(f"[PersistentEvaluator] Error during cleanup: {e}")
            finally:
                self.executor = None
        
        # Force another garbage collection after pool cleanup
        gc.collect()
        
        # Clear cached instances to free memory - ALL problem types (training set)
        if self.fss_instances_cache is not None:
            del self.fss_instances_cache
            self.fss_instances_cache = None
        
        if self.cvrp_instances_cache is not None:
            del self.cvrp_instances_cache
            self.cvrp_instances_cache = None
        
        if self.cvrptw_instances_cache is not None:
            del self.cvrptw_instances_cache
            self.cvrptw_instances_cache = None
        
        if self.qap_instances_cache is not None:
            del self.qap_instances_cache
            self.qap_instances_cache = None
        
        # Clear validation and test set caches
        if self.validation_fss_instances_cache is not None:
            del self.validation_fss_instances_cache
            self.validation_fss_instances_cache = None

        if self.validation_cvrp_instances_cache is not None:
            del self.validation_cvrp_instances_cache
            self.validation_cvrp_instances_cache = None

        if self.validation_cvrptw_instances_cache is not None:
            del self.validation_cvrptw_instances_cache
            self.validation_cvrptw_instances_cache = None

        if self.validation_qap_instances_cache is not None:
            del self.validation_qap_instances_cache
            self.validation_qap_instances_cache = None

        if self.test_fss_instances_cache is not None:
            del self.test_fss_instances_cache
            self.test_fss_instances_cache = None
        
        if self.test_cvrp_instances_cache is not None:
            del self.test_cvrp_instances_cache
            self.test_cvrp_instances_cache = None
        
        if self.test_cvrptw_instances_cache is not None:
            del self.test_cvrptw_instances_cache
            self.test_cvrptw_instances_cache = None
        
        if self.test_qap_instances_cache is not None:
            del self.test_qap_instances_cache
            self.test_qap_instances_cache = None

        self._split_manifest_cache.clear()
        self._reference_objectives_cache.clear()
        
        # Force garbage collection
        gc.collect()
        
        if self.verbose:
            print("[PersistentEvaluator] Memory cleanup completed")
