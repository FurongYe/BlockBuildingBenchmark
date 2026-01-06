import problem
import numpy as np

class Max_Balance(problem.MultiModalBase):
    def __init__(self, n_var, block_num):
        super().__init__(n_var, n_obj = 2)

        self.id = 1
        self.block_num = block_num

        block_length = int(self.n_var / self.block_num + 0.5)
        indexes = [np.array(range(block_length)) + (i * block_length) for i in range(self.block_num - 1)]
        indexes.append( np.array(range( block_length * (self.block_num - 1) , n_var) ) )
        self.set_block_index(indexes)
        for _ in range(self.block_num):
            self.set_block_function(problem.BlockFunction._OneMax)
    
    def _evaluate(self, X, out, *args, **kwargs):
        # if len(x) != self.n_var:
        #     raise ValueError("Solution length must be equal to the number of variables (n).")
        result = []
        states = []
        for x in X:
            block_values = [self.block_functions[i](x[self.block_index[i]]) for i in range(self.block_num)]

            objective_values = []

            objective_values.append(-problem.ObjectiveFunction._Max(block_values))
            objective_values.append(-problem.ObjectiveFunction._Balance(block_values,self.n_var))
            # print(block_values)
            result.append(objective_values)
            states.append(block_values)

        out['F'] = np.array(result)
        out['S'] = states


        