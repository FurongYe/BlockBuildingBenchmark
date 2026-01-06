import problem
import numpy as np

class Conflict_Conditions_REVERSE(problem.MultiModalBase):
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
            i = 0
            r = 0
            while i < self.block_num - 1:
                r += (((len(self.block_index[i]) + len(self.block_index[i+1])) / 2)  * ( block_values[i]/len(self.block_index[i]) + block_values[i+1]/len(self.block_index[i+1]) - (2 *  block_values[i]/len(self.block_index[i]) * block_values[i+1]/len(self.block_index[i+1])) ))
                i += 2
            objective_values.append(-r)

            r = block_values[2]
            for i in range(1,self.block_num):
                index = (i + 2) % 4
                if block_values[index-1] == len(self.block_index[index-1]):
                    r += block_values[index]
            objective_values.append(-r)
            result.append(objective_values)
            states.append(block_values)
        out['F'] = np.array(result)
        out['S'] = np.array(states)

        