import numpy as np
import math
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import root
import RABV
import time
import community_detection
from tqdm import tqdm
from collections import defaultdict


def calculate_epsilon_s(k, epsilon, delta):
    """
    This method is proposed in the paper
    Feldman V, McMillan A, Talwar K. Hiding among the clones: 
    A simple and nearly optimal analysis of privacy amplification 
    by shuffling[C]//2021 IEEE 62nd Annual Symposium on Foundations 
    of Computer Science (FOCS). IEEE, 2022: 954-964.

    :param k : minimum group size
    :param epsilon : privacy budget in CDP
    :param delta : failure factor
 
    :return epsilon_s : privacy budget in LDP

    """
    n = k * (k - 1) / 2
    def func(x):
        return math.log(1 + ((math.exp(x) - 1) / (math.exp(x) + 1)) * (8* math.sqrt(math.exp(x) * math.log(4 / delta))/ math.sqrt(n) + 8 * math.exp(x) / n)) - epsilon
    epsilon_s = root(func, epsilon).x[0] / k

    return epsilon_s


def grouping(mat, edgelist, k): 
    """
    This method is used to partite all users into several communities.

    :param mat : perturbed adjacency matrix (numpy int matrix)
    :param edgelist : perturbed edgelist (list of dicts)
    :param k : minimum group size
 
    :return groups : communities (list of lists)

    """
    # initialize groups
    groups = community_detection.louvain_communities(edgelist)
    groups = [list(i) for i in groups]

    # refine groups
    while 1:
        # construct feature matrix and similarity matrix
        f_m = np.zeros((len(groups), mat.shape[0])) 
        for group_id in range(len(groups)):
            selected_index = np.array(groups[group_id])
            group_sum = np.sum(mat[selected_index], axis = 0).reshape(1, -1)
            f_m[group_id] =  group_sum / len(groups[group_id])
        c_s = cosine_similarity(f_m)
        
        # determine combined groups
        max_sim = -1
        max_group_id = (-1,-1)
        for node_id in range(len(groups) - 1):
            for nei_id in range(node_id + 1, len(groups)):
                if (len(groups[node_id]) < k or len(groups[nei_id]) < k) and c_s[node_id][nei_id] > max_sim:
                    max_sim = c_s[node_id][nei_id]
                    max_group_id = (node_id, nei_id)
                    
        # combine two groups or terminate
        if max_sim == -1:
            break
        else:
            group_1 = groups[max_group_id[0]]
            group_2 = groups[max_group_id[1]]
            groups.append(group_1 + group_2)
            groups.remove(group_1)
            groups.remove(group_2)
    print("Get group information")
    return groups


def shuffling(groups, mat):
    """
    This method is used to shuffle the connectivity information of 
    the graphs and get the shuffled graph.

    :param groups : communities (list of lists)
    :param mat : perturbed adjacency matrix (numpy int matrix)
 
    :return shuf_el : shuffled edgelist (list of dicts)
    
    """
    
    # initialize the sshuffled edgelist
    shuf_el = [defaultdict(lambda: 0) for i in range(mat.shape[0])]
    
    # Shuffle edges within groups
    for group in tqdm(groups, position = 0):
        edges = []
        bits = []
        for uid_1 in range(len(group) - 1):
            for uid_2 in range(uid_1 + 1, len(group)):
                edges.append((group[uid_1], group[uid_2]))
                bits.append(mat[group[uid_1]][group[uid_2]])
        np.random.shuffle(bits)
        for e_id in range(len(edges)):
            if bits[e_id] == 1:
                shuf_el[edges[e_id][0]][edges[e_id][1]] += 1
                shuf_el[edges[e_id][1]][edges[e_id][0]] += 1
                
    # Shuffle edges between groups
    for group_id1 in tqdm(range(len(groups) - 1), position = 0):
        for group_id2 in range(group_id1 + 1, len(groups)):
            edges = []
            bits = []
            for uid_1 in range(len(groups[group_id1])):
                for uid_2 in range(len(groups[group_id2])):
                    edges.append((groups[group_id1][uid_1], groups[group_id2][uid_2]))
                    bits.append(mat[groups[group_id1][uid_1]][groups[group_id2][uid_2]])
            np.random.shuffle(bits)
            for e_id in range(len(edges)):
                if bits[e_id] == 1:
                    shuf_el[edges[e_id][0]][edges[e_id][1]] += 1
                    shuf_el[edges[e_id][1]][edges[e_id][0]] += 1

    return shuf_el


def SDPCD(mat, epsilon, k, delta):
    """
    This method is used to evaluate the efficiency of SDPCD.

    :param mat : original adjacency matrix (numpy int matrix)
    :param epsilon : privacy budget in CDP
    :param k : minimum group size
    :param delta : failure factor
 
    :return shuf_el : shuffled edgelist (list of dicts)
    
    """
    
    # calculate the injected noise controlled by epsilon_s
    epsilon_s = calculate_epsilon_s(k, epsilon, delta)
    
    # perturbation step
    pert_mat, pert_el = RABV.randomize_mat(mat, epsilon_s)
    
    # grouping step
    groups = grouping(pert_mat, pert_el, k)
    
    # shuffling step
    shuf_el = shuffling(groups, pert_mat)
    
    return shuf_el


def SDPCD_without_noise(mat, k):
    """
    This method is a variant of SDPCD, which only contains grouping and shuffling.

    :param mat : original adjacency matrix (numpy int matrix)
    :param k : minimum group size

    :return shuf_el : shuffled edgelist (list of dicts)
    
    """
    edgelist = [defaultdict(lambda: 0) for i in range(mat.shape[0])]
    for i in tqdm(range(mat.shape[0]), position = 0):
        for j in range(i + 1, mat.shape[1]):
            if mat[i][j] == 1:
                edgelist[i][j] += 1
                edgelist[j][i] += 1
    
    # grouping step
    groups = grouping(mat, edgelist, k)
    
    # shuffling step
    shuf_el = shuffling(groups, mat)
    
    return shuf_el


def SDPCD_without_group(mat, epsilon, delta):
    """
    This method is a variant of SDPCD, which only contains perturbation and shuffling.

    :param mat : original adjacency matrix (numpy int matrix)
    :param epsilon : privacy budget in CDP
    :param delta : failure factor

    :return shuf_el : shuffled edgelist (list of dicts)
    
    """
    # calculate the injected noise controlled by epsilon_s
    k = mat.shape[0]
    epsilon_s = calculate_epsilon_s(k, epsilon, delta)
    
    # perturbation step
    pert_mat, _ = RABV.randomize_mat(mat, epsilon_s)
    
    # shuffling step
    shuf_el = shuffling([range(k)], pert_mat)
    return shuf_el












