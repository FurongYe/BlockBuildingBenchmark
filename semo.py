import numpy as np
from copy import deepcopy
import sys
class SEMO:
    def __init__(self, problem, max_evaluations=1000, seed=None):
        """
        Initialize the SEMO algorithm.

        Args:
            n: Number of binary decision variables.
            objectives: Number of objectives.
            problem: The problem to be optimized.
            max_evaluations: Maximum number of fitness evaluations (default: 1000).
            seed: Random seed for reproducibility (default: None).
        """
        self.problem = problem
        self.n = self.problem.n_var
        self.n_obj = self.problem.n_obj
        self.max_evaluations = max_evaluations
        self.seed = seed
        self.repair_flag = False
        if seed is not None:
            np.random.seed(seed)

    def initialize_population(self):
        """
        Initialize the population with a single random solution.

        Returns:
            A list containing the initial solution and its objective values.
        """
        solution = np.random.randint(2, size=self.n)
        # out = {'F': []}
        # self.problem._evaluate([solution],out)
        # fitness = out['F'][0]
        if self.repair_flag:
            solution = self.repair._do(self.problem,[solution])[0]

        result = self.problem.evaluate([solution],evaluate_values_of = ["F", "S"],return_as_dictionary=True)
        fitness, state = result['F'][0],result['S'][0]
        
        return [(solution, fitness, state)]

    def mutate(self, solution, mutation_rate = 1.0):
        """
        Perform bit-flip mutation on the solution.

        Args:
            solution: A binary array representing the solution.

        Returns:
            A mutated solution.
        """
        mutated = deepcopy(solution)
        # mutation_strength = np.random.binomial(self.n, mutation_rate / self.n)
        # print(mutation_strength)
        
        
        # if self.problem.id == 3:
        #     mutation_strength = 2
        # else:
       
        if self.problem.id == 3:
            mutation_strength = 2
        else:
            mutation_strength = 1
        flip_index = np.random.choice(range(self.n), mutation_strength, replace=False)
        # flip_index = np.random.randint(self.n)
        for index  in flip_index:
            mutated[index] = 1 - mutated[index]  # Flip the bit
        if self.repair_flag:
            solution = self.repair._do(self.problem,[solution])[0]
        return mutated

    def dominates(self, a, b):
        """
        Check if solution `a` dominates solution `b`.

        Args:
            a: Objective values of solution `a`.
            b: Objective values of solution `b`.

        Returns:
            True if `a` dominates `b`, False otherwise.
        """
        return np.all(a <= b) and np.any(a < b)

    def update_population(self, population, new_solution, new_fitness, new_state):
        """
        Update the population by adding the new solution if it is non-dominated.

        Args:
            population: Current population of solutions.
            new_solution: A candidate solution to add.
            new_fitness: Objective values of the candidate solution.

        Returns:
            Updated population.
        """
        to_remove = []
        for i, (_, fitness, _) in enumerate(population):
            if self.dominates(new_fitness, fitness):
                to_remove.append(i)
            elif (self.dominates(fitness, new_fitness)) or (np.all(fitness == new_fitness)):
                return population, False  # Dominated by existing solution

        # Remove dominated solutions
        for index in sorted(to_remove, reverse=True):
            del population[index]

        # Add the new solution
        population.append((new_solution, new_fitness, new_state))
        population = self.sort_by_fitness(population)
        return population, True

    def sort_by_fitness(self, population):
        return sorted(population, key=lambda x: tuple(x[1]))

    def optimize(self, record=False):
        """
        Run the SEMO algorithm.

        Returns:
            Final population (Pareto front approximation).
        """
        population = self.initialize_population()
        evaluations = 1  # Start with initial solution evaluated
        
        # if record:
        #     print('generation evaluation id y')
        #     print(f"{evaluations} {evaluations} 1 {population[0][1]}" )

        while evaluations < self.max_evaluations:
            # Select a random solution from the population
            parent_solution, _, _ = population[np.random.randint(len(population))]

            # Create a new solution by mutation
            new_solution = self.mutate(parent_solution)
            result = self.problem.evaluate([new_solution],evaluate_values_of = ["F", "S"],return_as_dictionary=True)
            new_fitness, new_state = result['F'][0], result['S'][0]
        
            evaluations += 1

            # Update the population
            population, r_flag = self.update_population(population, new_solution, new_fitness, new_state)
            # if record & r_flag:
            #     id = 1
            #     for solution, fitness in population:
            #         print(f"{evaluations} {evaluations} 1 {fitness}" )
            #         id = id+1
            if record & r_flag:
                print(f"{evaluations} {1} F: {new_fitness} S: {new_state}" )
        for i, (_, fitness, state) in enumerate(population):
            output_string = f'solution {i+1}: F: {fitness} S: {state}'
            # for _ in fitness:
            #     output_string += f" {_}"
            # output_string += ' S: '
            # for _ in state:
            #     output_string += f" {_}"
            print(output_string)
        print("===run finished===")
        sys.stdout.flush()
        return population