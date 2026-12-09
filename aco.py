import random
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional, Union
import pandas as pd

# Define the Item class
class Item:
    """
    Initialize an item with a number and weight.

    :param item_number: Unique identifier for the item.
    :param item_weight: The weight of the item.
    """
    def __init__(self, item_number: int, item_weight: float):
        self.item_number: int = item_number
        self.item_weight: float = item_weight

# Define the Graph class
class Graph:
    """
    Initialize the graph with items, bins, and pheromone matrix based on the problem type.

    :param k: Number of items.
    :param b: Number of bins.
    :param problem_type: Type of the bin packing problem ('BPP1' or 'BPP2').
    """
    def __init__(self, k: int, b: int, problem_type: int):
        if problem_type == 1:
            # Weight for BPP1 (i)
            self.items: List[Item] = [Item(i, i) for i in range(1, k + 1)]
        elif problem_type == 2:
            # Weight for BPP2 ((i^2) / 2)
            self.items: List[Item] = [Item(i, (i ** 2) / 2) for i in range(1, k + 1)]
        self.bins: int = b
        # Create a 2D array of pheromones for each item and bin
        self.weights: np.ndarray = np.random.uniform(0, 1, (k, b))

    def update_pheromones(self, ants: List['Ant']) -> None:
        """
        Update pheromone levels based on each ant’s path fitness.

        :param ants: List of ants in the population.
        """
        for ant in ants:
            # Calculates fitness and ensures non-zero fitness for the pheromone update
            fitness_score: float = 100 / ant.fitness if ant.fitness != 0 else 0
            for item_idx, bin_idx in enumerate(ant.path):
                # Reinforces good pheromones that find improved solutions by adding the fitness
                self.weights[item_idx][bin_idx] += fitness_score

    def evaporate_pheromones(self, evaporation_rate: float) -> None:
        """
        Apply evaporation to all pheromone levels.

        :param evaporation_rate: The rate at which pheromones evaporate.
        """
        self.weights *= evaporation_rate

# Define the Ant class
class Ant:
    def __init__(self, graph: Graph):
        """
        Initialize an ant with a reference to the graph and an empty path.

        :param graph: The graph (bin packing problem) in which the ant operates.
        """
        self.graph: Graph = graph
        self.path: np.ndarray = np.zeros(len(graph.items), dtype=int)
        self.fitness: float = float('inf')  # Fitness starts as infinity

    def create_path(self) -> None:
        """
        Generate a path by selecting bins for each item based on pheromone levels.
        """
        pheromones: np.ndarray = self.graph.weights
        for item_idx in range(len(self.graph.items)):
            cumulative_sum: np.ndarray = np.cumsum(pheromones[item_idx])
            # Choose a bin based on the cumulative pheromone probabilities
            # Use .item() to ensure the last element is treated as a scalar
            choice: np.int_ = np.searchsorted(cumulative_sum, random.uniform(0, cumulative_sum[-1].item()))
            self.path[item_idx] = choice

    def calculate_fitness(self) -> float:
        """
        Calculate the fitness of the path, i.e., the balance of bin weights.

        :return: The fitness score, calculated as the difference between the max and min bin weights.
        """
        # Create a matrix of zeros to track the total weight in each bin
        bin_weights: np.ndarray = np.zeros(self.graph.bins)
        for item_idx, bin_idx in enumerate(self.path):
            # Update the weight of the specified bin
            bin_weights[bin_idx] += self.graph.items[item_idx].item_weight
        # Fitness is the difference between max and min bin weights
        self.fitness = max(bin_weights) - min(bin_weights)
        return self.fitness

# Main ACO loop
def run_aco(graph: Graph,p: int,max_evaluations: int,evaporation_rate: float
) -> Tuple[Ant, float, List[float], List[float], List[float], List[int]]:
    """
    Run the Ant Colony Optimization (ACO) algorithm to find the best solution to the problem.

    :param graph: The graph representing the problem to solve, which includes pheromone values and path updates.
    :param p: The number of ants to be used in the population.
    :param max_evaluations: The maximum number of fitness evaluations before stopping the algorithm.
    :param evaporation_rate: The rate at which pheromones evaporate after each iteration.
    :return: A tuple containing:
        - best_ant: The ant with the best fitness found during the optimization process.
        - best_fitness: The fitness score of the best_ant.
        - lowest_fitness: A list of the lowest fitness values recorded at each iteration.
        - average_fitness: A list of the average fitness values recorded at each iteration.
        - max_fitness: A list of the highest fitness values recorded at each iteration.
        - eval_counts: A list of the number of evaluations performed at each iteration.
    """
    # Initialize ants and variables
    ants: List[Ant] = [Ant(graph) for _ in range(p)]
    best_fitness = float('inf')
    best_ant = None
    evaluations = 0

    # Lists to store fitness metrics at each iteration
    lowest_fitness = []
    average_fitness = []
    max_fitness = []
    eval_counts = []

    # Main loop to run until the max evaluations are reached
    while evaluations < max_evaluations:
        fitness_values = []

        # Evaluate the fitness of the generated path
        for ant in ants:
            ant.create_path()
            ant_fitness = ant.calculate_fitness()
            fitness_values.append(ant_fitness)
            evaluations += 1
            if evaluations >= max_evaluations:
                break

            # Update the best solution if a better one is found
            if ant_fitness < best_fitness:
                best_fitness = ant_fitness
                best_ant = ant

        # Record fitness statistics for this iteration
        if fitness_values:
            lowest_fitness.append(min(fitness_values))
            average_fitness.append(np.mean(fitness_values))
            max_fitness.append(max(fitness_values))
            eval_counts.append(evaluations)

        # Update pheromones and evaporate them
        graph.update_pheromones(ants)
        graph.evaporate_pheromones(evaporation_rate)

    return best_ant, best_fitness, lowest_fitness, average_fitness, max_fitness, eval_counts


# Function to plot fitness values
def plot_fitness(
    evaluations: List[int],
    lowest_fitness: List[float],
    average_fitness: List[float],
    max_fitness: List[float],
    problem_type: int,
    p: int,
    e: float
):
    plt.figure(figsize=(10, 6))
    plt.plot(evaluations, lowest_fitness, label="Lowest Fitness", color='green', linewidth=2)
    plt.plot(evaluations, average_fitness, label="Average Fitness", color='blue', linestyle='--', linewidth=2)
    plt.plot(evaluations, max_fitness, label="Max Fitness", color='red', linestyle=':', linewidth=2)

    plt.xlabel('Evaluations', fontsize=12)
    plt.ylabel('Fitness', fontsize=12)
    plt.title(f'BPP{problem_type} | Ants (p) = {p}, Evaporation Rate (e) = {e}', fontsize=14)
    plt.legend()
    plt.grid(True)
    plt.show()


# Experiment settings for BPP1/2
def run_experiments(exp: List[Dict[str, int]], max_eval: int, seed_constant: int) -> None:
    """
    Run multiple experiments for the Bin Packing Problem (BPP1/2 using the Ant Colony Optimization (ACO) algorithm.

    For each experiment, the algorithm is run multiple times (5 iterations), and the fitness results are tracked.
    The fitness results are then plotted and printed.

    :param exp: A list of dictionaries, each representing an individual experiment with the following keys:
        - 'p': The number of ants in the population.
        - 'e': The evaporation rate for pheromone updates.
        - 'problem': The problem ID or configuration.
        - 'bins': The number of bins for the problem.
    :param max_eval: The maximum number of fitness evaluations to run for each experiment.
    :param seed_constant: Seed setting constant.

    :return: None. The function does not return any value. Instead, it prints the results and generates plots
             for each experiment.
    """
    experiment_results = []
    for experiment_index, experiment in enumerate(exp):
        avg_fitness_runs = []
        for run_index in range(5):  # Run each experiment 5 times
            # Set new seed
            seed = seed_constant + experiment_index * 5 + run_index
            random.seed(seed)
            np.random.seed(seed)
            print(f"[Experiment {experiment_index + 1}, Run {run_index + 1}] Seed = {seed}")
            # Extract parameters
            p: int = experiment['p']
            e: float = experiment['e']
            problem: int = experiment['problem']
            bins: int = experiment['bins']

            # Create a new Graph for each experiment
            graph: Graph = Graph(500, bins, problem)
            # Run the ACO algorithm and get the results
            best_ant, best_fitness, lowest_fitness, average_fitness, max_fitness, eval_counts = run_aco(
                graph, p, max_eval, e
            )
            # Plot fitness statistics
            plot_fitness(eval_counts, lowest_fitness, average_fitness, max_fitness, problem, p, e)
            # Print the best fitness found during the experiment
            print(f"Best fitness achieved: {best_fitness}")


# Function to run BPP1 experiments and summarize results in a table
# Function to run BPP1 experiments and summarize results in a table
def run_bpp_experiments_table(exp: List[Dict[str, Union[int, float]]], max_eval: int, seed_constant: int) -> pd.DataFrame:
    """
    Run experiments for BPP1 and 2, display a table with parameter values, average fitness,
    and best fitness using matplotlib.

    :param exp: List of experiment configurations.
    :param max_eval: Maximum number of evaluations per trial.
    :param seed_constant: Seed setting constant.

    :return: DataFrame summarizing average and best fitness for each experiment configuration.
    """
    results = []

    for experiment_index, experiment in enumerate(exp):
        # Extract experiment parameters
        p: int = experiment['p']      # Number of ants
        e: float = experiment['e']    # Evaporation rate
        problem: int = experiment['problem']  # Problem type (1 or 2)
        bins: int = experiment['bins']        # Number of bins

        # Run multiple trials and collect fitness metrics
        best_fitness_values = []
        avg_fitness_values = []

        for run_index in range(5):  # Run 5 trials for each experiment configuration
            # Set unique seed for reproducibility
            seed = seed_constant + experiment_index * 5 + run_index
            random.seed(seed)
            np.random.seed(seed)

            # Create a new Graph instance for the trial
            graph = Graph(500, bins, problem)

            # Run the ACO algorithm for this trial
            _, best_fitness, _, avg_fitness, _, _ = run_aco(graph, p, max_eval, e)

            # Collect the final fitness values
            best_fitness_values.append(best_fitness)
            avg_fitness_values.append(np.mean(avg_fitness))

        # Store results for this experiment in a structured format
        results.append({
            'Ants (p)': p,
            'Bins (b)': bins,
            'Evaporation Rate (e)': e,
            'Average Fitness': np.mean(avg_fitness_values),
            'Best Fitness': min(best_fitness_values)
        })

    # Convert results to a DataFrame for easier handling
    results_df = pd.DataFrame(results)

    # Display the DataFrame as a table using matplotlib
    fig, ax = plt.subplots(figsize=(8, 4))  # Adjust size as needed
    ax.axis('tight')
    ax.axis('off')
    ax.table(cellText=results_df.values, colLabels=results_df.columns, cellLoc='center', loc='center')
    plt.title(f"BPP{experiment['problem']} Experiment Results")
    plt.show()

    return results_df



# Experiment Settings
experiments_BPP1 = [
    {'p': 100, 'e': 0.90, 'problem': 1, 'bins': 10},
    {'p': 100, 'e': 0.60, 'problem': 1, 'bins': 10},
    {'p': 10,  'e': 0.90, 'problem': 1, 'bins': 10},
    {'p': 10,  'e': 0.60, 'problem': 1, 'bins': 10},
]

experiments_BPP2 = [
    {'p': 100, 'e': 0.90, 'problem': 2, 'bins': 50},
    {'p': 100, 'e': 0.60, 'problem': 2, 'bins': 50},
    {'p': 10,  'e': 0.90, 'problem': 2, 'bins': 50},
    {'p': 10,  'e': 0.60, 'problem': 2, 'bins': 50},
]

evaluation_cap: int = 10000
seed_const = 999
# Run the experiments
results_bpp1_df = run_bpp_experiments_table(experiments_BPP1, evaluation_cap, seed_const)
print("Results for BPP1 Experiments:")
print(results_bpp1_df)

results_bpp2_df = run_bpp_experiments_table(experiments_BPP2, evaluation_cap, seed_const)
print("Results for BPP2 Experiments:")
print(results_bpp2_df)

run_experiments(experiments_BPP1, evaluation_cap, seed_const)
run_experiments(experiments_BPP2, evaluation_cap, seed_const)

