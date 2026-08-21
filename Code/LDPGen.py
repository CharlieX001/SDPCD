import numpy as np
import random
from math import *
from sklearn.cluster import KMeans
from sklearn.metrics import *
from collections import defaultdict
from tqdm import tqdm

def initialize_group(nodeset, k_0 = 2):
    """
    This method is proposed to partite all node ids into k_0 groups.

    :param nodeset : node ids (list)
    :param k_0 : number of groups
    
    :return groups : partition of all nodes (list of lists)
    """
    np.random.shuffle(nodeset)
    groups = np.array_split(nodeset, k_0)
    groups = [np.array(i) for i in groups]
    return groups


def perturb_degree_vector(mat, groups, epsilon):
    """
    This method is proposed to perturb the degree vector from the 
    partition of nodes.

    :param mat : original adjacency matrix (numpy int matrix)
    :param groups : partition of all nodes (list of lists)
    :param epsilon : privacy budget
    
    :return p_d_v : perturbed degree vector
    """
    for group_index in range(len(groups)):
        partial_adjacency_matrix = mat[:, groups[group_index]]
        one_group_vector = np.sum(partial_adjacency_matrix, axis = 1).reshape(-1, 1)
        if group_index == 0:
            degree_vector = one_group_vector
        else:
            degree_vector = np.concatenate((degree_vector, one_group_vector), axis = 1)
        p_d_v = degree_vector + np.random.laplace(loc=0, scale = 1 / epsilon, size = degree_vector.shape).astype(np.int64)

    return p_d_v


def optimal_k1(d, epsilon):
    """
    This method is an objective function used to determine an optimized number of groups.
    """
    return d + ((d**2 - 2 * (1 + sqrt(5)) *d + 1) / epsilon)


def calculate_k1(p_d_v, epsilon):
    """
    This method is proposed to calculate an optimized number of groups.
    
    :param p_d_v : perturbed degree vector
    :param epsilon : privacy budget
    
    :return res: optimized number of groups
    
    """
    
    degree = np.sum(p_d_v, axis = 1).ravel()
    unique, counts = np.unique(degree, return_counts=True)

    k1 = 0
    total_node = 0
    for index in range(len(unique)):    
        if unique[index] <= 20 :
            opt_k1 = optimal_k1(unique[index] / 2, epsilon)
            k1 += counts[index] * opt_k1
            total_node += counts[index]
    res = int(np.median([ceil(k1 / total_node), 50, 2]))
    return res


def get_groups_from_kmeans(group_number, perturbed_vector):
    """
    This method is proposed to divide all nodes into several groups
    based on the number of groups and the perturbed degree vector of
    each node.
    
    :param group_number : number of groups
    :param perturbed_vector : perturbed degree vector
    
    :return groups: partition of all nodes (list of lists)
    
    """
    clustering_result = KMeans(n_clusters = group_number, random_state = 0).fit_predict(perturbed_vector)
    groups = []
    for cluster in np.unique(clustering_result):
        groups.append(np.where(clustering_result == cluster)[0])
        
    return groups


def refine_degree_vector(perturbed_vector_1, group_1, group_2):
    """
    This method is proposed to refine the perturbed degree vectors
    based on the two different partition of groups.
    
    :param perturbed_vector_1 : perturbed degree vector
    :param group_1 : partition of all nodes in the first round
    :param group_2 : partition of all nodes in the second round
    
    :return perturbed_vector_2: refined perturbed degree vector
    
    """
    
    transfer_matrix = np.zeros((len(group_1), len(group_1)))
    for column in range(transfer_matrix.shape[1]):
        for row in range(transfer_matrix.shape[1]):
            transfer_matrix[row][column] = len(set(group_1[row]) & set(group_2[column])) / len(group_1[row])
    perturbed_vector_2 = perturbed_vector_1 @ transfer_matrix

    return perturbed_vector_2


def generate_edges(perturbed_vector_2, group_2):
    """
    This method is used to generate the noisy graph based on 
    the perturbed degree vector and the partition of nodes.
    
    :param perturbed_vector_2: refined perturbed degree vector
    :param group_2 : partition of all nodes in the second round
    
    :return pert_el : perturbed edgelist (list of dicts)
    """
    
    num_of_nodes = perturbed_vector_2.shape[0]
    pert_el = [defaultdict(lambda: 0) for i in range(num_of_nodes)]
    for group_id in range(len(group_2)):
        partial_adjacency_matrix = perturbed_vector_2[group_2[group_id], :]
        one_group_vector = np.sum(partial_adjacency_matrix, axis = 0).reshape(1, -1)
        if group_id == 0:
            edges_between_groups = one_group_vector
        else:
            edges_between_groups = np.concatenate((edges_between_groups, one_group_vector), axis = 0)

    for g1 in tqdm(range(len(group_2)), position = 0):
        for g2 in range(g1, len(group_2)):
            for n1 in group_2[g1]:
                for n2 in group_2[g2]:
                    if n1 < n2:
                        prob1 = (perturbed_vector_2[n1][g2] * perturbed_vector_2[n2][g1]) / (edges_between_groups[g2][g1]+1)
                        prob2 = (perturbed_vector_2[n1][g2] * perturbed_vector_2[n2][g1]) / (edges_between_groups[g1][g2]+1)
                        prob = (prob1+prob2) / 2
                        value = random.random()
                        if value <= prob:
                            pert_el[n1][n2] = 1
                            pert_el[n2][n1] = 1

    return pert_el 



def LDPGen(mat, epsilon):
    """
    This method is proposed in Qin Z, Yu T, Yang Y, et al. Generating 
    synthetic decentralized social graphs with local differential privacy
    Proceedings of the 2017 ACM SIGSAC Conference on Computer and 
    Communications Security. 2017: 425-438.
    
    :param mat : original adjacency matrix (numpy int matrix)
    :param epsilon : privacy budget
    
    :return pert_el : perturbed edgelist (list of dicts)
    """
    
    epsilon_1 = epsilon / 2
    epsilon_2 = epsilon / 2

    initial_group = initialize_group(np.arange(len(mat)))

    perturbed_vector_0 = perturb_degree_vector(mat, initial_group, epsilon_1)

    k1 = calculate_k1(perturbed_vector_0, epsilon_1)

    group_1 = get_groups_from_kmeans(k1, perturbed_vector_0)

    perturbed_vector_1 = perturb_degree_vector(mat, group_1, epsilon_2)
    
    group_2 = get_groups_from_kmeans(k1, perturbed_vector_1)

    perturbed_vector_2 = refine_degree_vector(perturbed_vector_1, group_1, group_2)

    pert_el = generate_edges(perturbed_vector_2, group_2)

    return pert_el 

