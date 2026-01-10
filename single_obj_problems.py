import problem
import numpy as np

def UG_OneMax(N,num_blocks,logfile):
    return problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax), 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)

def UG_OneMax_Neg(N,num_blocks,logfile):
    return problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax), N, -np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)

def UG_Epistasis(N,num_blocks,logfile):
    return problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Epistasis), 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)

def UG_Jump(N,num_blocks,logfile):
    return problem.UndirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Jump), 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)

def UG_Mix(N,num_blocks,logfile):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    return problem.UndirectedGraphProblem(N,num_blocks,blocks, 0, np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)

def UG_Mix_Neg(N,num_blocks,logfile):
    blocks = []
    while (len(blocks) < num_blocks):
        blocks.extend([problem.BlockFunction._OneMax,problem.BlockFunction._LeadingOnes, problem.BlockFunction._Jump, problem.BlockFunction._Epistasis])
    blocks = np.array(blocks)
    if len(blocks) > num_blocks:
        blocks = blocks[:num_blocks]
    return problem.UndirectedGraphProblem(N,num_blocks,blocks, N, -np.ones(num_blocks), np.zeros((num_blocks,num_blocks)),logfile)

def DAG_OneMax(N,num_blocks,logfile):
    A = 0
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    return problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)

def DAG_OneMax_Re(N,num_blocks,logfile):
    A = N
    W = -np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i+1][i] = 1
    return problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._OneMax),A,W,E,logfile)

def DAG_LeadingOnes(N,num_blocks,logfile):
    A = 0
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    return problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._LeadingOnes),A,W,E,logfile)

def DAG_Jump(N,num_blocks,logfile):
    A = 0
    W = np.ones(num_blocks)
    E = np.zeros((num_blocks,num_blocks))
    for i in range(num_blocks-1):
        E[i][i+1] = 1
    return problem.DirectedGraphProblem(N,num_blocks,np.full(num_blocks,problem.BlockFunction._Jump),A,W,E,logfile)

def DAG_Mix(N,num_blocks,logfile):
    A = 0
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
    return problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)

def DAG_OneMax_Epistasis(N,num_blocks,logfile):
    A = 0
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
    return problem.DirectedGraphProblem(N,num_blocks,blocks,A,W,E,logfile)

def DAG_OneMax_Epistasis_Re(N,num_blocks,logfile):
    A = N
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
    A = N / 2
    W = np.ones(num_blocks)
    for i in range(num_blocks):
        if i % 2 == 0:
            W[i] = -1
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
    A = N / 2
    W = -np.ones(num_blocks)
    for i in range(num_blocks):
        if i % 2 == 0:
            W[i] = 1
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