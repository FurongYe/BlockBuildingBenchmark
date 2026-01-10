import single_obj_algorithms
import single_obj_problems
from multiprocessing import Pool
import numpy as np
from itertools import product
budget_factor = 5
budget_scaling  = 2
def run_algorithm(alg_name,problem_name,para,runs = 10):

    problem_cls = getattr(single_obj_problems, problem_name)
    problem = problem_cls(para[0],para[1],f"single_log/{problem_name}-{para[0]}-{para[1]}-{alg_name}.log")
    problem.set_optimum(np.ones(para[0]), para[0])
    alg_cls = getattr(single_obj_algorithms,alg_name)
    alg = alg_cls()
    r = 0
    while r < runs:
        alg(problem, r)
        r += 1
        if r < runs:
            problem.reset()

if __name__ == "__main__":
    algorithms = ["OnePlusLambdaEA","GHC","OnePlusLambdafGA","OnePlusLambdaLamdbdaEA","OnePlusLambdaLogNormEA","OnePlusLambdaTwoRateEA","OnePlusLambdaVarEA","RLS"]
    problems = ["UG_OneMax","UG_Epistasis","UG_Jump","UG_Mix","DAG_OneMax","DAG_LeadingOnes","DAG_Jump","DAG_Mix"]
    N_M_set = [(100,4),(500,4)]
    runs = [10]

    tasks = list(product(algorithms, problems,N_M_set,runs))

    with Pool(processes=len(tasks)) as pool:
        results = pool.starmap(run_algorithm,tasks)