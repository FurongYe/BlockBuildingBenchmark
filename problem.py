from copy import deepcopy
from math import inf
import numpy as np
from abc import ABC, abstractmethod
import os
from pymoo.core.problem import Problem
from typing import Callable, List, Any

class BlockFunction():
    @staticmethod
    def _OneMax(x):
        return sum(x)
    
    @staticmethod
    def _OneMin(x):
        return x - sum(x)
    
    @staticmethod
    def _LeadingOnes(x):
        i = 0
        while i < len(x):
            if x[i] == 0:
                break
            else:
                i+=1
        return i

    
    @staticmethod
    def _Epistasis(x, v=4):
        def _epistasis_transform(variables, v = 4):
            number_of_variables = len(variables)
            new_variables = []
            h = 0

            # Process full blocks of size v
            while h + v - 1 < number_of_variables:
                for i in range(v):
                    epistasis_result = -1
                    for j in range(v):
                        # same condition as C++: (v - j - 1 != (v - i - 1 - 1) % 4)
                        if (v - j - 1) != ((v - i - 1 - 1) % 4):
                            val = variables[j + h]
                            epistasis_result = val if epistasis_result == -1 else (epistasis_result != val)
                    new_variables.append(epistasis_result)
                h += v

            # Process remaining part < v
            if number_of_variables - h > 0:
                v2 = number_of_variables - h
                for i in range(v2):
                    epistasis_result = -1
                    for j in range(v2):
                        if (v2 - j - 1) != ((v2 - i - 1 - 1) % 4):
                            val = variables[h + j]
                            epistasis_result = val if epistasis_result == -1 else (epistasis_result != val)
                    new_variables.append(epistasis_result)

            return new_variables
        new_x = _epistasis_transform(x,v)
        return sum(new_x)

    @staticmethod
    def _Jump(x,k=2):
        f = sum(x)
        n = len(x)
        if f == n:
            return f
        if f <= n - k:
            return f + k
        return n - f
    
    @staticmethod
    def _Jump3(x,k=3):
        f = sum(x)
        n = len(x)
        if f == n:
            return f
        if f <= n - k:
            return f + k
        return n - f
    
    @staticmethod
    def _XOR(x):
        # x: binary list of even length, evaluated as XOR over pairs
        return sum(x[i] ^ x[i+1] for i in range(0, len(x), 2))

    
class ObjectiveFunction():
    @staticmethod
    def _Max(block_values):
        return max(block_values)

    @staticmethod
    def _Balance(block_values, threshold):
        nums = len(block_values)
        diff = 0
        for i in range(nums):
            for j in range(i+1, nums):
                diff += abs(block_values[i] - block_values[j])
        return threshold - sum(block_values) - diff
    
    @staticmethod
    def _ConditionedFitness(block_values, condition_values):
        result = block_values[-1]
        for i in len(block_values) - np.arange(2,len(block_values)):
            if block_values[i+1] >= condition_values:
                result += block_values[i+1]
            else:
                break
        return result

    @staticmethod
    def _LinearSum(block_values):
        return np.sum(np.arange(1,len(block_values) + 1) * np.array(block_values))
    

class BiObjectiveProblem(Problem):
    def __init__(self, n_var, block_num, log_file):
        super().__init__(n_var=n_var, n_obj=2, n_ieq_constr=0, xl=0, xu=10, vtype=int)
        self.n_var = n_var
        self.block_num = block_num
        self.n_obj = 2

        self.log_file = log_file
        self.f = None
        self.set_objectives()
        self.pareto = np.array([[-inf,-inf]])
        self.update_flag = False
        self.evaluations = 0
        self.run_id = 0
        if self.log_file != None:
            filename = self.get_outfile(log_file)
            self.output_file = open(filename,'w')
            self.title = "evaluations raw_y1 raw_y2 "
            for i in range(self.block_num-1):
                self.title += f"v{i+1} "
            self.title += f"v{self.block_num}\n"
            self.output_file.write(self.title)
            self.output_file.flush()
        

    def has_constraints(self):
        return False

    def get_outfile(self,filename):
        if not os.path.exists(filename):
            return filename

        name, ext = os.path.splitext(filename)
        i = 1
        while True:
            new_name = f"{name}-{i}{ext}"
            if not os.path.exists(new_name):
                return new_name
            i += 1

    @property
    def name(self):
        return self.__class__.__name__
    
    def dominates(self, a, b):
        return np.all(a >= b) and np.any(a > b)


    def update_pareto(self, new_fitness):
        # self.update_flag = False
        to_remove = []
        for i in range(len(self.pareto)):
            if self.dominates(new_fitness, self.pareto[i]):
                to_remove.append(i)
            elif (self.dominates(self.pareto[i], new_fitness)) or (np.all(self.pareto[i] == new_fitness)):
                return False  # Dominated by existing solution

        # Remove dominated solutions
        self.pareto = np.delete(self.pareto ,to_remove,axis=0)

        # Add the new solution
        self.pareto = np.append(self.pareto,[new_fitness],axis=0)
        # self.update_flag = True

        return True
    
    def updated(self):
        return self.update_flag

    def _evaluate(self, X, out, *args, **kwargs):
        # if len(x) != self.n_var:
        #     raise ValueError("Solution length must be equal to the number of variables (n).")
        result = []
        states = []
        
        for x in X:
            self.evaluations += 1
            objective_values = []

            objective_values.append(self.f[0].evaluate(x))
            objective_values.append(self.f[1].evaluate(x))
            # print(block_values)
            result.append(objective_values)
            states.append(self.f[0].block_values)

            if self.update_pareto(objective_values) & (self.log_file != None):
                line = f"{self.evaluations} {objective_values[0]} {objective_values[1]} "
                for i in range(self.block_num-1):
                    line += f"{self.f[0].block_values[i]} "
                line += f"{self.f[0].block_values[-1]}\n"
                self.output_file.write(line)
                self.output_file.flush()

        out['F'] = np.array(result)
        out['S'] = states


    # def evaluate(self,x):
    #     # if len(x) != self.n_var:
    #     #     raise ValueError("Solution length must be equal to the number of variables (n).")
        
        
    #     self.evaluations += 1
    #     objective_values = []

    #     objective_values.append(self.f[0].evaluate(x))
    #     objective_values.append(self.f[1].evaluate(x))
    #     # print(block_values)

    #     if self.update_pareto(objective_values) & (self.log_file != None):
    #         line = f"{self.evaluations} {objective_values[0]} {objective_values[1]} "
    #         for i in range(self.block_num-1):
    #             line += f"{self.f[0].block_values[i]} "
    #         line += f"{self.f[0].block_values[-1]}\n"
    #         self.output_file.write(line)
    #         self.output_file.flush()

    #     return objective_values

    def reset(self):
        self.evaluations = 0
        self.run_id += 1
        if self.log_file != None:
            self.output_file.write(self.title)
            self.output_file.flush()
        self.pareto = [[-inf,-inf]]

    @abstractmethod
    def set_objectives(self):
        pass

class BlockBuildingProblem():

    def get_outfile(self,filename):
        if not os.path.exists(filename):
            return filename

        name, ext = os.path.splitext(filename)
        i = 1
        while True:
            new_name = f"{name}-{i}{ext}"
            if not os.path.exists(new_name):
                return new_name
            i += 1

    def set_optimum(self, x, y):
        self.optimum.x = x
        self.optimum.y = y

    def __init__(self,n_var,A, W,E, log_file = None):
        self.n_var = n_var
        self.xl = np.zeros(n_var)
        self.xu = np.ones(n_var)
        self.seed = 0
        self.A = A
        self.W = W
        self.E = E
        self.log_file = log_file
        class optimum:
            pass
        self.optimum = optimum
        # Set random seed
        if self.seed is not None:
            np.random.seed(self.seed)

        self.block_functions: List[Callable[..., Any]] = []
        self.objective_functions: List[Callable[..., Any]] = []
        self.block_index = []
        self.block_values = []

        self.evaluations = 0
        self.best_f = -np.inf
        self.run_id = 1
        self.track_flag = False
        if self.log_file != None:
            filename = self.get_outfile(log_file)
            self.output_file = open(filename,'w')
            self.title = "evaluations raw_y "
            for i in range(len(self.W)-1):
                self.title += f"v{i+1} "
            self.title += f"v{len(self.W)}\n"
            self.output_file.write(self.title)
            self.output_file.flush()

    def reset(self):
        self.evaluations = 0
        self.run_id += 1
        self.best_f = -inf
        if self.log_file != None:
            self.output_file.write(self.title)
            self.output_file.flush()

    def set_block_function(self, func: Callable[..., Any]):
        self.block_functions.append(func)
    
    def set_block_index(self, block_index):
        self.block_index = deepcopy(block_index)

class UndirectedGraphProblem(BlockBuildingProblem):
    def __init__(self, n_var, n_block, block_functions, A, W, E,log_file = None):
        super().__init__(n_var, A, W, E,log_file)
        self.block_num = n_block
        block_length = int(self.n_var / self.block_num + 0.5)
        indexes = [np.array(range(block_length)) + (i * block_length) for i in range(self.block_num - 1)]
        indexes.append( np.array(range( block_length * (self.block_num - 1) , n_var) ) )
        self.set_block_index(indexes)
        for i in range(self.block_num):
            self.set_block_function(block_functions[i])
        
    def evaluate(self, x):
        self.block_values = np.array([self.block_functions[i](x[self.block_index[i]]) for i in range(self.block_num)])
        f = self.A + sum(self.W * self.block_values) + self.block_values.T @ self.E @ self.block_values
        if self.log_file != None:
            self.evaluations += 1
            if f >= self.best_f:
                self.best_f = f
                line = f"{self.evaluations} {f} "
                for i in range(self.block_num-1):
                    line += f"{self.block_values[i]} "
                line += f"{self.block_values[-1]}\n"
                self.output_file.write(line)
                self.output_file.flush()
        return f
        
class DirectedGraphProblem(BlockBuildingProblem):
    def __init__(self, n_var, n_block, block_functions, A, W, E, log_file = None):
        super().__init__(n_var, A, W, E,log_file)
        self.block_num = n_block
        block_length = int(self.n_var / self.block_num + 0.5)
        indexes = [np.array(range(block_length)) + (i * block_length) for i in range(self.block_num - 1)]
        indexes.append( np.array(range( block_length * (self.block_num - 1) , n_var) ) )
        self.set_block_index(indexes)
        for i in range(self.block_num):
            self.set_block_function(block_functions[i])
        self.cond = [len(self.block_index[i]) for _ in range(n_block)]
    
    def _g(self,v,cond):
        if v == cond:
            return 1
        return 0

    def set_cond(self,cond):
        self.cond = cond
   
    def _backward_reachable_single(self, j):
        visited = set([j])
        stack = [j]

        while stack:
            i = stack.pop()
            hs = np.where(self.E[:, i] == 1)[0]

            for h in hs:
                if h not in visited:
                    visited.add(h)
                    stack.append(h)
        visited.remove(j)
        return sorted(visited)

    
    def evaluate(self, x):
        self.block_values = np.array([self.block_functions[i](x[self.block_index[i]]) for i in range(self.block_num)])

        pre_cond = [self._backward_reachable_single(j) for j in range(self.block_num)]
        gs = np.ones(self.block_num)
        for j in range(self.block_num):
            for i in pre_cond[j]:
                g = self._g(self.block_values[i],self.cond[i] )
                gs[j] *= g
                if gs[j] == 0:
                    break
        block_values_c = self.block_values * gs

        f = self.A + sum(self.W * block_values_c)

        if self.log_file != None:
            self.evaluations += 1
            if f >= self.best_f:
                self.best_f = f
                line = f"{self.evaluations} {f} "
                for i in range(self.block_num -1 ):
                    line += f"{self.block_values[i]} "
                line += f"{self.block_values[-1]}\n"
                self.output_file.write(line)
                self.output_file.flush()
        return f
        

        

