from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3

from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.algorithms.moo.moead import MOEAD
from gsemo import GSEMO

from BLS import BLS
from semo import SEMO
from pymoo.util.ref_dirs import get_reference_directions
from pymoo_wrapper import WrapperProblem
# from pymoo_wrapper_SEMO import WrapperProblemSEMO
import numpy as np
import sys

def run_MOEAD(problem,budget=500000,runs = 10, seed = 1,popu_size = 50):
    ref_dirs = get_reference_directions("uniform", problem.n_obj,n_partitions=popu_size)
    exp_attrs = {'n_partitions' : f"{popu_size}"}
    wrapper_problem = WrapperProblem(problem, algorithm_name=f"MOEAD", algorithm_info=f"MOEAD_{popu_size}", exp_attributes=exp_attrs, fid=problem.n_obj * 10 + problem.id, folder_name=f"MOEAD")
    if problem.id == 2:
        algorithm = MOEAD(ref_dirs,
                        sampling=BinaryRandomSampling(),
                        crossover=UniformCrossover(prob=1.0),
                        mutation=BitflipMutation(prob=1, prob_var=1.0/problem.n_var))
    else:
        algorithm = MOEAD(ref_dirs,
                        sampling=BinaryRandomSampling(),
                        crossover=UniformCrossover(prob=1.0),
                        mutation=BitflipMutation(prob=1, prob_var=2.0/problem.n_var))
        
    for _ in range(runs):
        res = minimize(wrapper_problem,
                    algorithm,
                    termination=('n_eval', budget),
                    seed=seed+_
                    )
        for i, fitness in enumerate(res.opt):
            output_string = f'solution {i+1}: '
            for _ in fitness.F:
                output_string += f"F: {_}"
            for _ in fitness.S:
                output_string += f" S: {_}"
            print(output_string)
        print("===run finished===")
        sys.stdout.flush()
        wrapper_problem.reset()
            

def run_NSGA2(problem,budget=500000,runs = 10, seed=1, popu_size = 50):
    exp_attrs = {'pop_size' : f"{popu_size}"}
    wrapper_problem = WrapperProblem(problem, algorithm_name=f"NSGA2", algorithm_info=f"NSGA2_{popu_size}", exp_attributes=exp_attrs, fid=problem.n_obj * 10 + problem.id, folder_name=f"NSGA2")
    
    if problem.id == 2:
        algorithm = NSGA2(pop_size=popu_size,
                  sampling=BinaryRandomSampling(),
                  crossover=UniformCrossover(prob=1.0),
                  mutation=BitflipMutation(prob=1, prob_var=1.0/problem.n_var),
                  eliminate_duplicates = True)
    else:
    
        algorithm = NSGA2(pop_size=popu_size,
                  sampling=BinaryRandomSampling(),
                  crossover=UniformCrossover(prob=1.0),
                  mutation=BitflipMutation(prob=1, prob_var=2.0/problem.n_var),
                  eliminate_duplicates = True)
    for _ in range(runs):
        res = minimize(wrapper_problem,
                algorithm,
                termination=('n_eval', budget),
                seed=seed+_
                )
        for i, fitness in enumerate(res.opt):
            output_string = f'solution {i+1}: '
            for _ in fitness.F:
                output_string += f"F: {_}"
            for _ in fitness.S:
                output_string += f" S: {_}"
            print(output_string)
        print("===run finished===")
        sys.stdout.flush()
        wrapper_problem.reset()

def run_NSGA3(problem,budget=500000,runs = 10, seed=1, popu_size = 50):
    exp_attrs = {'pop_size' : f"{popu_size}"}
    wrapper_problem = WrapperProblem(problem, algorithm_name=f"NSGA3", algorithm_info=f"NSGA3_{popu_size}", exp_attributes=exp_attrs, fid=problem.n_obj * 10 + problem.id, folder_name=f"NSGA3")
    ref_dirs = get_reference_directions("uniform", problem.n_obj, n_partitions=popu_size)
    if problem.id == 2:
        algorithm = NSGA3(pop_size=100,
                  ref_dirs = ref_dirs,
                  sampling=BinaryRandomSampling(),
                  crossover=UniformCrossover(prob=1.0),
                  mutation=BitflipMutation(prob=1, prob_var=1.0/problem.n_var),
                  eliminate_duplicates = True)
    else:
        algorithm = NSGA3(pop_size=100,
                  ref_dirs = ref_dirs,
                  sampling=BinaryRandomSampling(),
                  crossover=UniformCrossover(prob=1.0),
                  mutation=BitflipMutation(prob=1, prob_var=2.0/problem.n_var),
                  eliminate_duplicates = True)
    for _ in range(runs):
        res = minimize(wrapper_problem,
                algorithm,
                termination=('n_eval', budget),
                seed=seed+_
                )
        for i, fitness in enumerate(res.opt):
            output_string = f'solution {i+1}: '
            for _ in fitness.F:
                output_string += f"F: {_}"
            for _ in fitness.S:
                output_string += f" S: {_}"
            print(output_string)
        print("===run finished===")
        sys.stdout.flush()
        wrapper_problem.reset()

def run_SMSEMOA(problem,budget=500000,runs = 10, seed=1,popu_size = 50):
    exp_attrs = {'pop_size' : f"{popu_size}"}
    wrapper_problem = WrapperProblem(problem, algorithm_name=f"SMSEMOA", algorithm_info=f"SMSEMOA_{popu_size}", exp_attributes=exp_attrs, fid=problem.n_obj * 10 + problem.id, folder_name=f"SMSEMOA")
    if problem.id == 2:
        algorithm = SMSEMOA(pop_size=popu_size,
                  sampling=BinaryRandomSampling(),
                  crossover=UniformCrossover(prob=1.0),
                  mutation=BitflipMutation(prob=1, prob_var=1.0/problem.n_var),
                  eliminate_duplicates = True)
    else:
        algorithm = SMSEMOA(pop_size=popu_size,
                  sampling=BinaryRandomSampling(),
                  crossover=UniformCrossover(prob=1.0),
                  mutation=BitflipMutation(prob=1, prob_var=2.0/problem.n_var),
                  eliminate_duplicates = True)
    for _ in range(runs):
        res = minimize(wrapper_problem,
                    algorithm,
                    termination=('n_eval', budget),
                    seed=seed+_
                    )
        for i, fitness in enumerate(res.opt):
            output_string = f'solution {i+1}: '
            for _ in fitness.F:
                output_string += f"F: {_}"
            for _ in fitness.S:
                output_string += f" S: {_}"
            print(output_string)
        print("===run finished===")
        sys.stdout.flush()
        wrapper_problem.reset()     

def run_GSEMO(problem,budget=500000,runs=10,seed=1):
    wrapper_problem = WrapperProblem(problem, algorithm_name=f"GSEMO", algorithm_info=f"GSEMO", exp_attributes = {'pop_size' : f"{1}"}, fid=problem.n_obj * 10 + problem.id, folder_name=f"GSEMO")
    for _ in range(runs):
        gsemo = GSEMO(wrapper_problem, budget, seed=seed+_)
        gsemo.optimize(record=True)
        wrapper_problem.reset()

def run_SEMO(problem,budget=500000,runs=10,seed=1):
    wrapper_problem = WrapperProblem(problem, algorithm_name=f"SEMO", algorithm_info=f"SEMO", exp_attributes = {'pop_size' : f"{1}"}, fid=problem.n_obj * 10 + problem.id, folder_name=f"SEMO")
    for _ in range(runs):
        semo = SEMO(wrapper_problem, budget, seed=seed+_)
        semo.optimize(record=True)
        wrapper_problem.reset()


def run_BLS(problem,budget=500000,runs=10,seed=1):
    wrapper_problem = WrapperProblem(problem, algorithm_name=f"BLS", algorithm_info=f"BLS",  exp_attributes = {'pop_size' : f"{1}"}, fid=problem.n_obj * 10 + problem.id, folder_name=f"BLS")
    # problem = NKlandscape(10,3)
    # exp_attrs = {'popsize' : f"{1}"}
    # wrapper_problem = WrapperProblem(problem, algorithm_name=f"UGSEMO", algorithm_info=f"{100}", exp_attributes=exp_attrs, fid=1, folder_name=f"UGSEMO")

    for _ in range(runs):
        dgsemo = BLS(wrapper_problem, budget, seed=seed+_)
        dgsemo.optimize()
        wrapper_problem.reset()



