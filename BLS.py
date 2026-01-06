import numpy as np
from copy import deepcopy
import random
from scipy.stats import rankdata
import sys
class BLS:
    class Solution:
        def __init__(self,x,operator = 0):
            self.x = x
            self.operator = operator
        
        def evaluate(self,evaluate_function):
            self.y = evaluate_function([self.x])
            return self.y
        
        def set_operator(self,operator):
            self.operator = operator


    class Population:
        def __init__(self,solutions, fitness):
            self.X = np.array(solutions)
            self.fitness = np.array(fitness)
            self.ranks = [rankdata(self.fitness[:,i], method='min') - 1 for i in range(len(self.fitness[0]))]
            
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


        def update_population(self, new_solution, new_fitness):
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
            for i in range(len(self.X)):
                if self.dominates(new_fitness, self.fitness[i]):
                    to_remove.append(i)
                elif (self.dominates(self.fitness[i], new_fitness)) or (np.all(self.fitness[i] == new_fitness)):
                    return False  # Dominated by existing solution

            # Remove dominated solutions
            self.X = np.delete(self.X ,to_remove,axis=0)
            self.fitness = np.delete(self.fitness ,to_remove,axis=0)

            # Add the new solution
            self.X = np.append(self.X,[new_solution],axis=0)
            # print(self.fitness)
            # print(new_fitness)
            self.fitness = np.append(self.fitness,new_fitness,axis=0)
            for i in range(len(self.fitness[0])):
                self.ranks[i] = rankdata(self.fitness[:,i], method='min') - 1
            return True

    def __init__(self, problem, max_evaluations=1000, seed=None):
        """
        Initialize the GSEMOA algorithm.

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

        # Set random seed
        if seed is not None:
            np.random.seed(seed)

    def initialize_population(self):
        """
        Initialize the population with a single random solution.

        Returns:
            A list containing the initial solution and its objective values.
        """
        solution = self.Solution(np.random.randint(2, size=self.n))
        fitness = solution.evaluate(self.problem.evaluate)[0]
        return [solution], [fitness]

    def mutate(self, solution : Solution, operator, domain):
        """
        Perform bit-flip mutation on the solution.

        Args:
            solution: A binary array representing the solution.

        Returns:
            A mutated solution.
        """
        mutated = deepcopy(solution)
        mutation_strength = operator
        if len(domain) == 0:
            flip_index = np.random.choice(range(self.n), mutation_strength, replace=False)
        else:
            flip_index = np.random.choice(domain, mutation_strength, replace=False)
        # flip_index = np.random.randint(self.n)
        for index in flip_index:
            mutated.x[index] = 1 - mutated.x[index]  # Flip the bit
        # mutated.set_operator(mutation_strength)
        return mutated
    
    def flip(self, solution : Solution, indexs):
        """
        Perform bit-flip mutation on the solution.

        Args:
            solution: A binary array representing the solution.

        Returns:
            A mutated solution.
        """
        mutated = deepcopy(solution)
        flip_index = indexs
        # flip_index = np.random.randint(self.n)
        for index  in flip_index:
            mutated.x[index] = 1 - mutated.x[index]  # Flip the bit
        # mutated.set_operator(len(indexs))
        return mutated


    def optimize(self):
        """
        Run the GSEMOA algorithm.

        Returns:
            Final population (Pareto front approximation).
        """
        x, fitness = self.initialize_population()
        population = self.Population(x,fitness)
        evaluations = 1  # Start with initial solution evaluated

        
        mr = 1.0 / self.problem.n_var
        while evaluations < self.max_evaluations:
            # Select a random solution from the population
            parent_index = np.random.randint(len(population.X))
            parent_solution = population.X[parent_index]
            # Neighborhood step
            indexes = []
            exindexes = set(range(self.problem.n_var))
            if len(population.X) > 2:
                
                for i in range(self.problem.n_obj):
                    p_rank = population.ranks[i][parent_index]
                    neighbours = np.where(population.ranks[i]==p_rank)[0]
                    
                    if p_rank != population.ranks[i].min():
                        gap = 1
                        while True:
                            se = np.where(population.ranks[i] == (p_rank - gap))[0]
                            if len(se) > 0:
                                neighbours = np.concatenate([neighbours,se])
                            if (p_rank - gap) == population.ranks[i].min():
                                break
                            gap += 1
                    nonflip = set()
                    for n in neighbours:
                        tmp_index = np.where(parent_solution.x == population.X[n].x)[0]
                        if (len(tmp_index) + 1) == len(parent_solution.x):
                            nonflip.update(np.where(parent_solution.x != population.X[n].x)[0])
                        exindexes.intersection_update(tmp_index)
                
                indexes.extend(list(set(range(self.problem.n_var)) - exindexes))

            indexes = np.array(indexes,dtype=int)
            exindexes = np.array(list(exindexes),dtype=int)

            for i in indexes:
                if i in nonflip:
                    continue
                new_solution = self.flip(parent_solution,[i])
                new_fitness = new_solution.evaluate(self.problem.evaluate)
                flag = population.update_population(new_solution, new_fitness)
                if flag:
                    print(0)
                evaluations += 1

            # Create a new solution by mutation

        
            while True:
                mt = np.random.binomial( self.problem.n_var,mr)
                if mt > 0:
                    break
            new_solution = self.mutate(parent_solution,mt,exindexes)
            new_fitness = new_solution.evaluate(self.problem.evaluate)
            flag = population.update_population(new_solution, new_fitness)
            if flag:
                print(mt)
            evaluations += 1

        i = 0
        for f in population.fitness:
            output_string = f'solution {i+1}: '
            for _ in f:
                output_string += f" {_}"
            print(output_string)
            i+=1
        print("===run finished===")
        sys.stdout.flush()
        return population