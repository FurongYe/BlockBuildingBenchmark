import math
import problem
import numpy as np

# F1
def UG_OneMax(N,num_blocks,logfile):
    p = problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax), 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.ones(N))
    return p

def UG_OneMax_Neg(N,num_blocks,logfile):
    p = problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax), N, -np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.zeros(N))
    return p

# F4
def UG_Epistasis(N,num_blocks,logfile):
    p = problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Epistasis), 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.ones(N),N)
    return p

#F2
def UG_LeadingOnes(N,num_blocks,logfile):
    p = problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes), 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.ones(N))
    return p


def UG_LeadingOnes_Neg(N,num_blocks,logfile):
    p = problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes), N, -np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.zeros(N))
    return p

# F3
def UG_Jump(N,num_blocks,logfile):
    p = problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Jump), 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.ones(N))
    return p

#F5
def UG_Mix(N,num_blocks,logfile):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    
    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    opt = N
    for i in range(len(indexes)):
        if i % 4 == 2:
            opt += 3
    
    p =  problem.UndirectedGraphProblem(N,num_blocks,blocks, 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.ones(N),opt)
    return p


#F6
def UG_Mix_kband(N,num_blocks,logfile,k=2):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    
    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks):
        for j in range(i,num_blocks):
            if (j - i >= 1) & (j - i <= k):
                E[i][j] = 1
    p =  problem.UndirectedGraphProblem(N,num_blocks,blocks, 0, np.ones(num_blocks), E,logfile)
    return p

# F7
def UG_Mix_dis(N,num_blocks,logfile,k=2):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    
    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks):
        for j in range(i,num_blocks):
                E[i][j] = j - i
    p =  problem.UndirectedGraphProblem(N,num_blocks,blocks, 0, np.ones(num_blocks), E,logfile)
    return p


# F8
def UG_Mix_e_dis(N,num_blocks,logfile,k=2):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    
    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks):
        for j in range(i,num_blocks):
                E[i][j] = np.exp(i - j)
    p =  problem.UndirectedGraphProblem(N,num_blocks,blocks, 0, np.ones(num_blocks), E,logfile)
    return p

#F9
def UG_Mix_kband_dw(N,num_blocks,logfile,k=2):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    
    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks):
        for j in range(i,num_blocks):
            if (j - i >= 1) & (j - i <= k):
                E[i][j] = 1
    W = np.ones(num_blocks)
    A = 0
    for i in range(num_blocks):
        W[i] = W[i] * pow(-1,i)
        A += len(indexes[i]) * (1-pow(-1,i)) / 2
    p =  problem.UndirectedGraphProblem(N,num_blocks,blocks, A, W, E,logfile)
    return p

# F10
def UG_Mix_dis_dw(N,num_blocks,logfile,k=2):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    
    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks):
        for j in range(i,num_blocks):
                E[i][j] = j - i
    A = 0
    W = np.ones(num_blocks)
    for i in range(num_blocks):
        W[i] = W[i] * pow(-1,i)
        A += len(indexes[i]) * (1-pow(-1,i)) / 2
    p =  problem.UndirectedGraphProblem(N,num_blocks,blocks, A, W, E,logfile)
    return p


# F11
def UG_Mix_e_dis_dw(N,num_blocks,logfile,k=2):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    
    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks):
        for j in range(i,num_blocks):
                E[i][j] = np.exp(i - j)
    A = 0
    W = np.ones(num_blocks)
    for i in range(num_blocks):
        W[i] = W[i] * pow(-1,i)
        A += len(indexes[i]) * (1-pow(-1,i)) / 2
    p =  problem.UndirectedGraphProblem(N,num_blocks,blocks, A, W, E,logfile)
    return p


def UG_Mix_Neg(N,num_blocks,logfile):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    opt = N
    for i in range(len(indexes)):
        if i % 4 == 2:
            opt += 3
    p = problem.UndirectedGraphProblem(N,num_blocks,blocks, N, -np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)
    p.set_optimum(np.zeros(N),opt)
    return p

# F12
def DAG_OneMax(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)
    p.set_optimum(np.ones(N))
    return p

def DAG_OneMax_Re(N,num_blocks,logfile):
    A = np.full(num_blocks,int(N/num_blocks))
    W = -np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i+1][i] = 1
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)
    p.set_cond(np.zeros(num_blocks))
    p.set_optimum(np.zeros(N),N)
    return p

def DAG_OneMax_Re_W1(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    C = np.full(num_blocks,int(N/num_blocks))
    for i in range(num_blocks):
        if i % 4 == 1:
            W[i] = -1
            A[i] = int(N/num_blocks)
            C[i] = 0

    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)
    p.set_cond(C)
    p.set_optimum(np.zeros(N),N)
    return p

def DAG_OneMax_Re_W2(N,num_blocks,logfile):
    A = np.full(num_blocks,int(N/num_blocks))
    W = -np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i+1][i] = 1
    C = np.full(num_blocks,0)
    for i in range(num_blocks):
        if i % 4 in [1,2]:
            W[i] = 1
            A[i] = 0
            C[i] = int(N/num_blocks)
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)
    p.set_cond(C)
    p.set_optimum(np.zeros(N),N)
    return p

# F13
def DAG_LeadingOnes(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    p =  problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes),A,W,E,logfile)
    p.set_optimum(np.ones(N))
    return p


def DAG_LeadingOnes_Re(N,num_blocks,logfile):
    A = np.full(num_blocks,int(N/num_blocks))
    W = -np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i+1][i] = 1
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes),A,W,E,logfile)
    p.set_cond(np.zeros(num_blocks))
    p.set_optimum(np.zeros(N),N)
    return p

def DAG_LeadingOnes_Re_W1(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    C = np.full(num_blocks,int(N/num_blocks))
    for i in range(num_blocks):
        if i % 4 == 1:
            W[i] = -1
            A[i] = int(N/num_blocks)
            C[i] = 0

    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes),A,W,E,logfile)
    p.set_cond(C)
    p.set_optimum(np.zeros(N),N)
    return p

def DAG_LeadingOnes_Re_W2(N,num_blocks,logfile):
    A = np.full(num_blocks,int(N/num_blocks))
    W = -np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i+1][i] = 1
    C = np.full(num_blocks,0)
    for i in range(num_blocks):
        if i % 4 in [1,2]:
            W[i] = 1
            A[i] = 0
            C[i] = int(N/num_blocks)
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes),A,W,E,logfile)
    p.set_cond(C)
    p.set_optimum(np.zeros(N),N)
    return p

# F15
def DAG_Epistasis(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    p =  problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Epistasis),A,W,E,logfile)
    p.set_optimum(np.ones(N),N)
    return p



# F14
def DAG_Jump(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Jump),A,W,E,logfile)

    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    cond = [len(index) + 3 for index in indexes]
    p.set_cond(cond)
    p.set_optimum(np.ones(N))
    return p

# F16
def DAG_Mix(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    for i in range(num_blocks-1):
        E[i][i+1] = 1

    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    cond = [len(index) for index in indexes]
    for i in range(len(indexes)):
        if i % 4 == 2:
            cond[i] = len(indexes[i]) + 3

    p =  problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)
    p.set_cond(cond)
    p.set_optimum(np.ones(N),sum(cond))
    return p


# F17
def DAG_OneMax_kl(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    L1 =[]
    L2 =[]
    L3 =[]

    for i in range(num_blocks):
        if i % 3 == 0:
            L1.append(i)
        elif i % 3 == 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)

    return p

# F18
def DAG_LeadingOnes_kl(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    L1 =[]
    L2 =[]
    L3 =[]

    for i in range(num_blocks):
        if i % 3 == 0:
            L1.append(i)
        elif i % 3 == 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    p =  problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes),A,W,E,logfile)
    return p

# F20
def DAG_Epistasis_kl(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    L1 =[]
    L2 =[]
    L3 =[]

    for i in range(num_blocks):
        if i % 3 == 0:
            L1.append(i)
        elif i % 3 == 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    p =  problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Epistasis),A,W,E,logfile)
    p.set_optimum(np.ones(N),N)
    return p

# F19
def DAG_Jump_kl(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    L1 =[]
    L2 =[]
    L3 =[]

    for i in range(num_blocks):
        if i % 3 == 0:
            L1.append(i)
        elif i % 3 == 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Jump),A,W,E,logfile)

    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    cond = [len(index) + 3 for index in indexes]
    p.set_cond(cond)
    p.set_optimum(np.ones(N))
    return p

# F21
def DAG_Mix_kl(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    L1 =[]
    L2 =[]
    L3 =[]

    for i in range(num_blocks):
        if i % 3 == 0:
            L1.append(i)
        elif i % 3 == 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1

    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    cond = [len(index) for index in indexes]
    for i in range(len(indexes)):
        if i % 4 == 2:
            cond[i] = len(indexes[i]) + 3

    p =  problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)
    p.set_cond(cond)
    p.set_optimum(np.ones(N),sum(cond))
    return p


# F22
def DAG_OneMax_ktree(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    L1 =[0]
    L2 =[]
    L3 =[]

    k = int((-1 + math.sqrt(4 * num_blocks - 3) / 2) + 0.5)
    for i in range(1,num_blocks):
        if i < k + 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)

    return p

# F23
def DAG_LeadingOnes_ktree(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    L1 =[0]
    L2 =[]
    L3 =[]

    k = int((-1 + math.sqrt(4 * num_blocks - 3) / 2) + 0.5)
    for i in range(1,num_blocks):
        if i < k + 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    p =  problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes),A,W,E,logfile)
    return p

# F24
def DAG_Epistasis_ktree(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    L1 =[0]
    L2 =[]
    L3 =[]

    k = int((-1 + math.sqrt(4 * num_blocks - 3) / 2) + 0.5)
    for i in range(1,num_blocks):
        if i < k + 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    p =  problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Epistasis),A,W,E,logfile)
    p.set_optimum(np.ones(N),N)
    return p

# F25
def DAG_Jump_ktree(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    L1 =[0]
    L2 =[]
    L3 =[]

    k = int((-1 + math.sqrt(4 * num_blocks - 3) / 2) + 0.5)
    for i in range(1,num_blocks):
        if i < k + 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1
    p = problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Jump),A,W,E,logfile)

    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    cond = [len(index) + 3 for index in indexes]
    p.set_cond(cond)
    p.set_optimum(np.ones(N))
    return p

# F26
def DAG_Mix_ktree(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    L1 =[0]
    L2 =[]
    L3 =[]

    k = int((-1 + math.sqrt(4 * num_blocks - 3) / 2) + 0.5)
    for i in range(1,num_blocks):
        if i < k + 1:
            L2.append(i)
        else:
            L3.append(i)

    for i in L2:
        for j in L1:
            E[j][i] = 1
    
    for i in L3:
        for j in L2:
            E[j][i] = 1

    block_length = int(N / num_blocks + 0.5)
    indexes = [np.array(range(block_length)) + (i * block_length) for i in range(num_blocks - 1)]
    indexes.append( np.array(range( block_length * (num_blocks - 1) , N) ) )
    cond = [len(index) for index in indexes]
    for i in range(len(indexes)):
        if i % 4 == 2:
            cond[i] = len(indexes[i]) + 3

    p =  problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)
    p.set_cond(cond)
    p.set_optimum(np.ones(N),sum(cond))
    return p

def DAG_OneMax_Epistasis(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._Epistasis, problem.BlockFunction._OneMax, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    for i in range(num_blocks-1):
        E[i][i+1] = 1

    p = problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)
    p.set_optimum(N)
    return p

def DAG_OneMax_Epistasis_Re(N,num_blocks,logfile):
    A = np.full(num_blocks,int(N/num_blocks))
    W = -np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._Epistasis, problem.BlockFunction._OneMax, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    for i in range(num_blocks-1):
        E[i+1][i] = 1
    p = problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)
    p.set_cond(np.zeros(num_blocks))  
    return p

def DAG_OneMax_Epistasis_R1(N,num_blocks,logfile):
    A = np.zeros(num_blocks)
    W = np.ones(num_blocks)
    for i in range(num_blocks):
        if i % 2 == 0:
            W[i] = -1
            A[i] = int(N/num_blocks)
    E = np.zeros((num_blocks,num_blocks))

    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._Epistasis, problem.BlockFunction._OneMax, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    for i in range(num_blocks-1):
        E[i][i+1] = 1

    p = problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)
    cond = np.full(num_blocks, int(N/num_blocks))
    for i in range(num_blocks):
        if i % 2 == 0:
            cond[i] = 0
    p.set_cond(cond)
    return p

def DAG_OneMax_Epistasis_R2(N,num_blocks,logfile):
    A = np.full(num_blocks, int(N/num_blocks))
    W = -np.ones(num_blocks)
    for i in range(num_blocks):
        if i % 2 == 0:
            W[i] = 1
            A[i] = 0
    E = np.zeros((num_blocks,num_blocks))

    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._Epistasis, problem.BlockFunction._OneMax, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]

    for i in range(num_blocks-1):
        E[i+1][i] = 1

    p = problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)
    cond = np.full(num_blocks, int(N/num_blocks))
    

    for i in range(num_blocks):
        if i % 2 != 0:
            cond[i] = 0
    p.set_cond(cond)
    return p

