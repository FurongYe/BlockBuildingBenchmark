
from itertools import combinations
import numpy as np
import math
class GHC:
    def __init__(self, budget_factor = 5, budget_scaling = 2):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling

    def reset(self):
        self.iterations = 0

    def __call__(self, f, seed= 1):
        self.seed = seed
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
        self.mutation_rate = (1.0 / n)
        x = rng.integers(0,2,n)
        fx = f.evaluate(x)
        idx = 0
        while f.evaluations < budget:

            y = x.copy()
            y[idx] = 1 - y[idx] 
            idx = (idx + 1) % n
            fy = f.evaluate(y)

            
            if fy >= fx:
                x, fx = y, fy

            if fy >= f.optimum.y:
                break
        return fx, x


class MuPlusOneGA:
    def __init__(self, budget_factor = 5, budget_scaling = 2, lam = 10):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.mu = 2
        self.pc = 0.7

    def __call__(self, f,seed = 1) -> tuple[float, np.ndarray]:
        self.seed = seed
        
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
        self.mutation_rate = 1.0 / n

        X = [rng.integers(0,2,n),rng.integers(0,2,n)]
        while np.all(X[0] == X[1]):
            X[1] = rng.integers(0,2,n)
        
        fX = [f.evaluate(x) for x in X]

        best_f = min(fX)
        for i in range(len(fX)):
            if fX[i] == best_f:
                best_x = X[i]
                break
        while f.evaluations < budget:
            parent_idx = rng.integers(0,self.mu)
            y = X[parent_idx].copy()
            
            if rng.random() < self.pc:
                child_idx = rng.integers(0,self.mu)
                while child_idx == parent_idx:
                    child_idx = rng.integers(0,self.mu)
                
                for _ in range(n):
                    if rng.random() < 0.5:
                        y[_] = X[child_idx][_]
            

            
            for _ in range(n):
                if rng.random() < 1.0/n:
                    y[_] = 1 - y[_]

                
            fy = f.evaluate(y)

            f_array = fX.copy()
            f_array.append(fy)
            min_f = min(f_array)
            S = [i for i, v in enumerate(f_array) if v == min_f]
            if len(S) > 2:
                comb = list(combinations(S,2))
                max_d = 0
                max_pair = ()
                for pair in comb:
                    if pair[1] != self.mu:
                        dis = sum(X[pair[0]] != X[pair[1]])
                    else:
                        dis = sum(X[pair[0]] != y)
                    if dis >= max_d:
                        max_d = dis
                        max_pair = pair
                S.remove(max_pair[0])
                S.remove(max_pair[1])
            
            chosen_index = S[rng.integers(0,len(S))]
            if chosen_index < self.mu:
                fX[chosen_index] = fy
                X[chosen_index] = y.copy()

        

            if best_f < fy:
                best_f, best_x = fy, y
            
            if best_f >= f.optimum.y:
                print(f.evaluations,f.optimum.y,best_f)
                break

        return fy, best_x


class MuPlusOneGA_Ori:
    def __init__(self, budget_factor = 5, budget_scaling = 2, lam = 10):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.mu = 2
        self.pc = 0.7

    def __call__(self, f,seed = 1) -> tuple[float, np.ndarray]:
        self.seed = seed
        
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
        self.mutation_rate = 1.0 / n

        # Initialize x within bounds (PBO: binary {0,1})
        
        X = [rng.integers(0,2,n),rng.integers(0,2,n)]
        while np.all(X[0] == X[1]):
            X[1] = rng.integers(0,2,n)
        
        fX = [f.evaluate(x) for x in X]

        best_f = min(fX)
        for i in range(len(fX)):
            if fX[i] == best_f:
                best_x = X[i]
                break
        while f.evaluations < budget:
            parent_idx = rng.integers(0,self.mu)
            y = X[parent_idx].copy()
            
            if rng.random() < self.pc:
                child_idx = rng.integers(0,self.mu)
                while child_idx == parent_idx:
                    child_idx = rng.integers(0,self.mu)
                
                for _ in range(n):
                    if rng.random() < 0.5:
                        y[_] = X[child_idx][_]
            

            
            for _ in range(n):
                if rng.random() < 1.0/n:
                    y[_] = 1 - y[_]

                
            fy = f.evaluate(y)

            f_array = fX.copy()
            f_array.append(fy)
            min_f = min(f_array)
            S = [i for i, v in enumerate(f_array) if v == min_f]
            
            chosen_index = S[rng.integers(0,len(S))]
            if chosen_index < self.mu:
                fX[chosen_index] = fy
                X[chosen_index] = y.copy()

        

            if best_f < fy:
                best_f, best_x = fy, y
            
            if best_f >= f.optimum.y:
                print(f.evaluations,f.optimum.y,best_f)
                break

        return fy, best_x


class OnePlusLambdaEA:
    def __init__(self, budget_factor = 5, budget_scaling = 2, lam = 10):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.lam = lam

    def __call__(self, f,seed = 1) -> tuple[float, np.ndarray]:
        self.seed = seed
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
        self.mutation_rate = 1.0 / n

        # Initialize x within bounds (PBO: binary {0,1})
       
        x = rng.integers(0,2,n)
        fx = f.evaluate(x)


        while f.evaluations < budget:
            # Generate λ offspring
            best_y = None
            best_fy = None

            for _ in range(self.lam):
                ell = rng.binomial(n, self.mutation_rate)
                while ell < 1:
                    ell = rng.binomial(n, self.mutation_rate)
                idx = rng.choice(n, size=ell, replace=False)

                y = x.copy()
                y[idx] = 1 - y[idx]
                fy = f.evaluate(y)
                self.last_ell = int(ell)

                if best_y is None:
                    best_y, best_fy = y, fy
                else:
                    if fy >= best_fy:
                        best_y, best_fy = y, fy

            if best_fy >= fx:
                x, fx = best_y, best_fy
            
            if best_fy >= f.optimum.y:
                break

        return fx, x
    

class OnePlusLambdafGA:
    def __init__(self, budget_factor = 5, budget_scaling = 2, lam = 10, beta = 1.5):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.lam = lam
        self.beta = beta

    _rng = None
    _cdf = None
    def _prepare_powerlaw_sampler(self, n: int):
        k = np.arange(1, n + 1, dtype=float)
        w = k ** (-self.beta)
        p = w / w.sum()
        cdf = np.cumsum(p)
        self._cdf = cdf

    def _sample_ell(self) -> int:
        u = self._rng.random()
        return int(1 + np.searchsorted(self._cdf, u))
    
    
    def __call__(self, f, seed=1) -> tuple[float, np.ndarray]:
        self.seed = seed
        self._rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
        self.mutation_rate = 1.0 / n

        self._prepare_powerlaw_sampler(n)
        x = self._rng.integers(0,2,n)
        fx = f.evaluate(x)


        while f.evaluations < budget:
            best_y = None
            best_fy = None

            for _ in range(self.lam):
                ell = self._sample_ell()
                while ell < 1:
                    ell = self._sample_ell()
                idx = self._rng.choice(n, size=ell, replace=False)

                y = x.copy()
                y[idx] = 1 - y[idx]
                fy = f.evaluate(y)

                self.last_ell = int(ell)

                if best_y is None:
                    best_y, best_fy = y, fy
                else:
                    if fy >= best_fy:
                        best_y, best_fy = y, fy

            if best_fy >= fx:
                x, fx = best_y, best_fy
            
            if best_fy >= f.optimum.y:
                break

        return fx, x


class OnePlusLambdaLamdbdaEA:
    def __init__(self, budget_factor = 5, budget_scaling = 2, lam = 10, b = 2.0/3.0, a = pow(1.5,0.25)):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.lam = lam
        self.b = b
        self.a = a

    def sample_conditional_binomial(self, p: float, n: int) -> int:
        k = sum(1 for _ in range(n) if self.rng.random() < p)
        count = 1
        while (k < 1):
            k = sum(1 for _ in range(n) if self.rng.random() < p)
            count += 1
            if count > 50:
                return 1
        return k
    
    def __call__(self, f, seed = 1) -> tuple[float, np.ndarray]:
        self.seed = seed
        self.rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)

       
        x = self.rng.integers(0,2,n)
        fx = f.evaluate(x)


        while f.evaluations < budget:
            best_m_y = None
            best_m_fy = None


            update_lambda_flag = False
            
            mutation_rate = self.lam / n
            crossover_rate = 1 / self.lam
            ell = self.sample_conditional_binomial(mutation_rate,n)

            for _ in range(int(self.lam)):
                
                y = x.copy()
                idx = self.rng.choice(n, size=ell, replace=False)
                y[idx] = 1 - y[idx]
                fy = f.evaluate(y)

                if best_m_y is None:
                    best_m_y, best_m_fy = y, fy
                else:
                    if fy > best_m_fy:
                        best_m_y, best_m_fy = y, fy


            for _ in range(int(self.lam)):
                update_flag = False
                y = x.copy()
                for i in range(n):
                    if self.rng.uniform() < crossover_rate:
                        y[i] = best_m_y[i]
                        if x[i] != best_m_y[i]:
                            update_flag = True
                
                if not update_flag:
                    fy = fx
                elif np.all(y == best_m_y):
                    fy = best_m_fy
                else:
                    fy = f.evaluate(y)


                if fy > fx:
                    update_lambda_flag = True
                if fy >= fx:
                    x, fx = y, fy
            
            if best_m_fy > fx:
                update_lambda_flag = True
                x, fx = best_m_y, best_m_fy
                
            if fx >= f.optimum.y:
                break

            if update_lambda_flag:
                self.lam = max(self.lam * self.b, 1)
            else:
                self.lam = min(self.lam * 2, n)
        return fx, x


class OnePlusLambdaLogNormEA:
    def __init__(self, budget_factor = 5, budget_scaling = 2, lam = 10):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.lam = lam

    def sample_conditional_binomial(self, p: float, n: int) -> int:
        k = sum(1 for _ in range(n) if self.rng.random() < p)
        count = 1
        while (k < 1):
            k = sum(1 for _ in range(n) if self.rng.random() < p)
            count += 1
            if count > 50:
                return 1
        return k
    
    def __call__(self, f, seed = 1) -> tuple[float, np.ndarray]:
        self.seed = seed
        self.rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
       
        x = self.rng.integers(0,2,n)
        fx = f.evaluate(x)

        mutation_rate = 0.2


        while f.evaluations < budget:
            best_y = None
            best_fy = None
            

            for _ in range(self.lam):
                tmp_mr = 1.0 / (1.0 + (((1.0 - mutation_rate) / mutation_rate) * math.exp(0.22 * self.rng.normal(0,1))))
                ell = self.sample_conditional_binomial(tmp_mr,n)
                idx = self.rng.choice(n, size=ell, replace=False)

                y = x.copy()
                y[idx] = 1 - y[idx]
                fy = f.evaluate(y)

                if best_y is None:
                    best_y, best_fy, win_r = y, fy, tmp_mr
                else:
                    if fy > best_fy:
                        best_y, best_fy, win_r = y, fy, tmp_mr

    
            if best_fy >= fx:
                x, fx = best_y, best_fy
            
            if best_fy >= f.optimum.y:
                break

            mutation_rate = win_r

        return fx, x


class OnePlusLambdaNormEA:
    def __init__(self, budget_factor = 5, budget_scaling = 2,lam=10, r=2.0):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.lam = lam
        self.r = r

    def __call__(self, f, seed = 1) -> tuple[float, np.ndarray]:
        self.seed = seed
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
       
        x = rng.integers(0,2,n)
        fx = f.evaluate(x)


        while f.evaluations < budget:
            best_y = None
            best_fy = None

            mean = self.r
            std = math.sqrt(self.r * (1-self.r/n))
            for _ in range(self.lam):
                
                ell = min(math.floor(rng.normal(mean,std)),n / 2)
                while ell < 1:
                    ell = min(math.floor(rng.normal(mean,std)),n / 2)
                idx = rng.choice(n, size=ell, replace=False)

                y = x.copy()
                y[idx] = 1 - y[idx]
                fy = f.evaluate(y)

                if best_y is None:
                    best_y, best_fy, win_r = y, fy, ell
                else:
                    if fy > best_fy:
                        best_y, best_fy, win_r = y, fy, ell

    
            if best_fy >= fx:
                x, fx = best_y, best_fy
            
            if best_fy >= f.optimum.y:
                break

            self.r = win_r

        return fx, x

class OnePlusLambdaTwoRateEA:
    def __init__(self, budget_factor = 5, budget_scaling = 2,lam = 10, r=2.0):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.lam = lam
        self.r = r
    
    def __call__(self, f, seed = 1) -> tuple[float, np.ndarray]:
        self.seed = seed
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
       
        x = rng.integers(0,2,n)
        fx = f.evaluate(x)


        while f.evaluations < budget:
            best_y = None
            best_fy = None

            p_low = (self.r / (2.0 * n))
            p_high = (2.0 * self.r / n)

            for i in range(self.lam):
                
                if i < self.lam // 2:
                    mutation_rate = p_low
                else:
                    mutation_rate = p_high
                
                ell = rng.binomial(n, mutation_rate)
                while ell < 1:
                    ell = rng.binomial(n, mutation_rate)
                idx = rng.choice(n, size=ell, replace=False)

                y = x.copy()
                y[idx] = 1 - y[idx]
                fy = f.evaluate(y)
                self.last_ell = int(ell)

                if best_y is None:
                    best_y, best_fy, win_mr = y, fy, mutation_rate
                else:
                    if fy >= best_fy:
                        best_y, best_fy, win_mr = y, fy, mutation_rate
                

            if best_fy >= fx:
                x, fx = best_y, best_fy
            
            if best_fy >= f.optimum.y:
                break

            self.r = win_mr * n
            if rng.random() < 0.5:
                if rng.random() < 0.5:
                    self.r = p_low * n
                else:
                    self.r = p_high * n

            if self.r < 2.0:
                self.r = 2.0
            elif self.r > n / 4.0:
                self.r = n / 4.0

        return fx, x


class OnePlusLambdaVarEA:
    def __init__(self, budget_factor = 5, budget_scaling = 2, lam = 10, r = 2, F=0.98):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling
        self.lam = lam
        self.r = r
        self.F = F

    def __call__(self, f, seed) -> tuple[float, np.ndarray]:

        self.seed = seed
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
       
        x = rng.integers(0,2,n)
        fx = f.evaluate(x)
        c = 0
        no_update = 0

        while f.evaluations < budget:
            best_y = None
            best_fy = None

            mean = self.r
            std = math.sqrt(pow(self.F,c) * self.r * (1-self.r/n))
            for _ in range(self.lam):
                
                ell = min(math.floor(rng.normal(mean,std)),n / 2)
                while ell < 1:
                    ell = min(math.floor(rng.normal(mean,std)),n / 2)
                idx = rng.choice(n, size=ell, replace=False)

                y = x.copy()
                y[idx] = 1 - y[idx]
                fy = f.evaluate(y)

                if best_y is None:
                    best_y, best_fy, win_r = y, fy, ell
                else:
                    if fy > best_fy:
                        no_update = 0
                        best_y, best_fy, win_r = y, fy, ell
                    else:
                
                        no_update += 1
    
            if best_fy >= fx:
                x, fx = best_y, best_fy
            
            if best_fy >= f.optimum.y:
                break

            if win_r == self.r:
                c += 1
            else:
                self.r = win_r
                c = 0
            
            if no_update > n / 2:
                c = 0
                no_update = 0

        return fx, x

class OnePlusOneEA:
    def __init__(self, budget_factor = 5, budget_scaling = 2):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling


    def reset(self):
        self.algorithm_id = np.random.default_rng().integers(10**9)
        self.iterations = 0

    def __call__(self, f, seed = 1):
        self.seed = seed
        rng = np.random.default_rng(self.seed)

        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
        self.mutation_rate = (1.0 / n)
        x = rng.integers(0,2,n)
        fx = f.evaluate(x)

        while f.evaluations < budget:
            ell = rng.binomial(n, self.mutation_rate)
            while ell < 1:
                ell = rng.binomial(n, self.mutation_rate)
            idx = rng.choice(n, size=ell, replace=False)

            y = x.copy()
            y[idx] = 1 - y[idx]
            fy = f.evaluate(y)

            
            if fy >= fx:
                x, fx = y, fy

            if fy >= f.optimum.y:
                break
        return fx, x

class RLS:
    def __init__(self, budget_factor = 5, budget_scaling = 2):
        self.budget_factor = budget_factor
        self.budget_scaling = budget_scaling

    def reset(self):
        self.algorithm_id = np.random.default_rng().integers(10**9)
        self.iterations = 0

    def __call__(self, f, seed= 1):
        self.seed = seed
        rng = np.random.default_rng(self.seed)
        n = f.n_var
        budget = self.budget_factor * pow(n,self.budget_scaling)
        self.mutation_rate = (1.0 / n)
        x = rng.integers(0,2,n)
        fx = f.evaluate(x)

        while f.evaluations < budget:
            ell = 1
            idx = rng.choice(n, size=ell, replace=False)

            y = x.copy()
            y[idx] = 1 - y[idx]
            fy = f.evaluate(y)

            
            if fy >= fx:
                x, fx = y, fy

            if fy >= f.optimum.y:
                break
        return fx, x

