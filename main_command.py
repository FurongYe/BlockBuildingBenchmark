import sys
from run_algorithm import run_GSEMO,run_MOEAD,run_NSGA2,run_SMSEMOA,run_SEMO
from max_balance import Max_Balance
from sum_xor import Sum_XOR
from conflict_conditions import Conflict_Conditions
from selection_minimal import Selection_Min
from multiprocessing import Pool
from sum_divers import Sum_DIVERSE
from conflict_conditions_reverse import Conflict_Conditions_REVERSE

def run_algorithm(algorithm_name, problem_name, dim, budget):
    runs = 10
    block_num = 4
    if problem_name == "Max_Balance":
        problem = Max_Balance(dim,block_num)
    elif problem_name == "Sum_XOR":
        problem = Sum_XOR(dim,block_num)
    elif problem_name == "Sum_DIVERSE":
        problem = Sum_DIVERSE(dim,block_num)
    elif problem_name == "Conflict_Conditions":
        problem = Conflict_Conditions_REVERSE(dim,block_num)
    elif problem_name == "Selection_Min":
        problem = Selection_Min(dim,block_num)

    if algorithm_name == "GSEMO":
        run_GSEMO(problem,budget,runs)
    elif algorithm_name == "SEMO":
        run_SEMO(problem,budget,runs)
    elif algorithm_name == "MOEAD":
        run_MOEAD(problem,budget,runs)
    elif algorithm_name == "NSGA2":
        run_NSGA2(problem,budget,runs)
    elif algorithm_name == "SMSEMOA":
        run_SMSEMOA(problem,budget,runs)

if __name__ == "__main__":
    algorithm = sys.argv[1]
    problem = sys.argv[2]
    dim = int(sys.argv[3])
    budget = int(sys.argv[4])
    # algorithm = "NLS"
    # problem = "Knapsack"
    # dim = 1000
    # budget = 5000
    
    run_algorithm(algorithm,problem,dim,budget)