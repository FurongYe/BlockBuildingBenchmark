from socket import VM_SOCKETS_INVALID_VERSION
import problem
import numpy as np

from single_obj_problems import *

class OneMinMax(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
    
        self.set_objectives()
        self.set_id(1)

    def set_objectives(self):
        self.f = [UG_OneMax(self.n_var,self.block_num, None),UG_OneMax_Neg(self.n_var,self.block_num, None)]
    
class UG_Mix_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)

        self.set_objectives()
        self.set_id(3)

    def set_objectives(self):
        self.f = [UG_Mix(self.n_var,self.block_num, None),UG_Mix_Neg(self.n_var,self.block_num, None)]

class DAG_OneMax_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        self.set_objectives()
        self.set_id(4)

    def set_objectives(self):
        self.f = [DAG_OneMax(self.n_var,self.block_num, None),DAG_OneMax_Re(self.n_var,self.block_num, None)]

class DAG_OneMax_bi_Re(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        self.set_objectives()
        self.set_id(8)

    def set_objectives(self):
        self.f = [DAG_OneMax_Re_W1(self.n_var,self.block_num, None),DAG_OneMax_Re_W2(self.n_var,self.block_num, None)]

class DAG_LeadingOnes_bi_Re(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        self.set_objectives()
        self.set_id(8)

    def set_objectives(self):
        self.f = [DAG_LeadingOnes_Re_W1(self.n_var,self.block_num, None),DAG_LeadingOnes_Re_W2(self.n_var,self.block_num, None)]

class DAG_Epistasis_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        self.set_objectives()
        self.set_id(7)

    def set_objectives(self):
        self.f = [DAG_OneMax_Epistasis(self.n_var,self.block_num, None),DAG_OneMax_Epistasis_Re(self.n_var,self.block_num, None)]

class DAG_Mix_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        self.set_objectives()
        self.set_id(5)

    def set_objectives(self):
        self.f = [DAG_OneMax_Epistasis_R1(self.n_var,self.block_num, None),DAG_OneMax_Epistasis_R2(self.n_var,self.block_num, None)]

class DAG_LeadingOnes_Bi(problem.BiObjectiveProblem):
    def __init__(self, n_var, block_num, logfile = None):
        super().__init__(n_var, block_num, logfile)
        self.set_objectives()
        self.set_id(10)

    def set_objectives(self):
        self.f = [DAG_LeadingOnes(self.n_var,self.block_num, None),DAG_LeadingOnes_Re(self.n_var,self.block_num, None)]