from copy import deepcopy
import numpy as np
import itertools

from pymoo.core.problem import Problem
from typing import Callable, List, Any


class BlockFunction():
    @staticmethod
    def _OneMax(x):
        return sum(x)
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
    def _Epistasis(x):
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
        new_x = _epistasis_transform(x)
        return sum(new_x)
            


    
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
    
    
class UndirectedGraphProblem(Problem):

    def __init__(self,n_var,n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj,  xl=np.zeros(n_var), xu=np.ones(n_var), vtype=int)
        """
        Base class of multi-modal multi-objective (discrete) optimization problems
        """
        self.seed = 0

        # Set random seed
        if self.seed is not None:
            np.random.seed(self.seed)

        self.block_functions: List[Callable[..., Any]] = []
        self.objective_functions: List[Callable[..., Any]] = []
        self.block_index = []

    def set_block_function(self, func: Callable[..., Any]):
        self.block_functions.append(func)
    
    def set_block_index(self, block_index):
        self.block_index = deepcopy(block_index)

        

