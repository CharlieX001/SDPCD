import numpy as np
import random
import math
from collections import defaultdict
from tqdm import tqdm

def initialize_group(nodeset, k_0):
    """
    This method is proposed to partite all node ids into k_0 groups.

    :param nodeset : node ids (list)
    :param k_0 : number of groups
    
    :return groups : partition of all nodes (list of lists)
    """
    np.random.shuffle(nodeset)
    groups = np.array_split(nodeset, k_0)
    return groups


def geomtricMechanism(value, epsilon, sensitivity = 1):
    """
    This method is proposed to perturb a value using geomtric Mechanism

    :param value : original value
    :param epsilon : privacy budget
    :param sensitivity : global sensitivity of a function
    
    :return pert_v : perturbed value
    """
    unif_rv = random.random() - 0.5
    scale = -epsilon / sensitivity
    unif_rv *= 1 + np.exp(scale)
    sgn = -1 if unif_rv < 0 else 1
    pert_v = int(np.round(value + sgn * np.floor(np.log(sgn * unif_rv) / scale)))
    return pert_v


def LouvainDP(mat, k, epsilon):
    """
    This method is proposed in Nguyen H H, Imine A, Rusinowitch M. 
    Detecting communities under differential privacy[C]//Proceedings 
    of the 2016 ACM on Workshop on Privacy in the Electronic Society. 
    2016: 83-93.
    
    :param mat : original adjacency matrix (numpy int matrix)
    :param k : number of nodes in a supernodes
    :param epsilon : privacy budget

    
    :return new_edgelist : perturbed edgelist (list of dict)
    :return groups: groups of supernodes
    """

    number_of_nodes = len(mat)
    n_1 = (number_of_nodes // k) - 1
    epsilon_2 = 0.01
    epsilon_1 = epsilon - epsilon_2
    alpha = np.exp(-epsilon_1)
    
    # get supernodes and weights between these supernodes
    groups = initialize_group(np.arange(number_of_nodes, dtype = "int"), n_1)
    new_edgelist = [defaultdict(lambda: 0) for i in range(n_1)]
    E_0 = []
    for g_id in tqdm(range(n_1), position = 0):
        for nei_id in range(g_id, n_1):
            temp_mat = mat[groups[g_id], :]
            temp_mat = temp_mat[:, groups[nei_id]]
            if g_id == nei_id:
                wt = np.sum(temp_mat) // 2
            else:
                wt = np.sum(temp_mat)
            if wt != 0:
                new_edgelist[g_id][nei_id] = wt
                new_edgelist[nei_id][g_id] = wt
            else:
                E_0.append((g_id, nei_id))

    # filter edges with threshold
    m_1 = np.sum([len(i) for i in new_edgelist]) + np.random.laplace(loc=0, scale = 1 / epsilon_2, size = 1).astype(np.int64)
    m_0 = n_1 * (n_1 + 1) // 2
    
    if m_1[0] < 0:
        m_1 = 0
    elif m_1[0] > m_0:
        m_1 = m_0 - 1
    else:
        m_1 = m_1[0]

    theta = math.ceil(math.log((1 + alpha) * m_1 / (m_0 - m_1), alpha))
    s = int((m_0 - m_1) * pow(alpha, theta) / (1 + alpha))
    delete = []
    for n_id in tqdm(range(len(new_edgelist)), position = 0):
        for nei_id, wt in new_edgelist[n_id].items():
            if n_id <= nei_id:
                value = geomtricMechanism(wt, epsilon_1)
                if value < theta:
                     delete.append((n_id, nei_id))
                else:
                    new_edgelist[n_id][nei_id] = value
                    new_edgelist[nei_id][n_id] = value
    for ele in delete:
        new_edgelist[ele[0]].pop(ele[1])
        if ele[0] != ele[1]:
            new_edgelist[ele[1]].pop(ele[0])
    np.random.shuffle(E_0) 

    # add noise edges between non-connected supernodes
    for num in range(min(s, len(E_0))):
        prob = random.random()
        w = int(math.log(1-prob, alpha) - 1 + theta)
        if w > 0:
            new_edgelist[E_0[num][0]][E_0[num][1]], new_edgelist[E_0[num][1]][E_0[num][0]] = w, w
    
    return new_edgelist, groups

def from_com_to_group(com, groups):
    """
    This method is proposed to get the groups of nodes from the
    partition of supernodes.
    
    :param com : nodes contained in each supernode
    :param groups : groups of supernodes

    
    :return new_groups: groups of nodes
    """
    new_groups = []
    for c in com:
        one_group = []
        for ele in c:
            one_group = one_group + list(groups[ele])
        new_groups.append(one_group)

    return new_groups