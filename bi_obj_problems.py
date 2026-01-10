from socket import VM_SOCKETS_INVALID_VERSION
import problem
import numpy as np

from single_obj_problems import *

class OneMinMax(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        # self.n_var = n_var
        # self.block_num = block_num
        self.set_objectives()

    def set_objectives(self):
        self.f = [UG_OneMax(self.n_var,self.block_num, None),UG_OneMax_Neg(self.n_var,self.block_num, None)]
    
class UG_Mix_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        # self.n_var = n_var
        # self.block_num = block_num
        self.set_objectives()

    def set_objectives(self):
        self.f = [UG_Mix(self.n_var,self.block_num, None),UG_Mix_Neg(self.n_var,self.block_num, None)]

class DAG_OneMax_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        # self.n_var = n_var
        # self.block_num = block_num
        self.set_objectives()

    def set_objectives(self):
        self.f = [DAG_OneMax(self.n_var,self.block_num, None),DAG_OneMax_Re(self.n_var,self.block_num, None)]

class DAG_Epistasis_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        # self.n_var = n_var
        # self.block_num = block_num
        self.set_objectives()

    def set_objectives(self):
        self.f = [DAG_OneMax_Epistasis(self.n_var,self.block_num, None),DAG_OneMax_Epistasis_Re(self.n_var,self.block_num, None)]

class DAG_Mix_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        # self.n_var = n_var
        # self.block_num = block_num
        self.set_objectives()

    def set_objectives(self):
        self.f = [DAG_OneMax_Epistasis_R1(self.n_var,self.block_num, None),DAG_OneMax_Epistasis_R2(self.n_var,self.block_num, None)]