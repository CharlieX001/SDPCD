import numpy as np
import RABV
import math
from scipy.optimize import minimize


def fun(args):
    """
    This method is proposed to design the objective function for finding 
    an optimized allocation of privacy budget to perturb the degree vector 
    and the adjacency matrix.

    :param args : variables in an objective function
 
    :return v : an objective function
    """
    
    epsilon, L, n = args
    v = lambda alpha: ((((1 - alpha[0]) * epsilon * L) ** 2 + 6 * (n ** 2)) /  (((1 - alpha[0]) * epsilon * (L ** 2)) ** 2)) * ((1/(16 * (np.exp(alpha[0] * epsilon)/(1+np.exp(alpha[0] * epsilon))-0.5)**2))-(2*L/(n*(n-1)) - 0.5)**2)

    return v
     

def con(args):
    """
    This method is proposed to design the constraints for finding 
    an optimized allocation of privacy budget to perturb the degree vector 
    and the adjacency matrix.

    :param args : values in a constraint
 
    :return cons : constraints
    """
    x1min, x1max = args
    cons = ({'type': 'ineq', 'fun': lambda alpha: alpha[0] - x1min},{'type': 'ineq', 'fun': lambda alpha: -alpha[0] + x1max})
    return cons
      
      
def optimal_alpha(epsilon, L, n):
    """
    This method is proposed to find an optimized allocation of privacy
    budget to perturb the degree vector and the adjacency matrix.

    :param epsilon : privacy budget
    :param L : number of edges
    :param n : number of nodes
 
    :return alpha : anoptimized value to allocate the privacy budget
    """
    args = (epsilon, L, n) 

    args1 = (0,1)
    cons = con(args1)
    x0 = np.asarray((0.9))

    alpha = minimize(fun(args), x0,constraints=cons).x[0]

    return alpha


def mergeTwoNoisyDegree(v1, r1, v2, r2):
    """
    This method is proposed to refine a noisy degree vector.
    
    """
    return v1*r2/(r1+r2) + v2*r1/(r1+r2)


def mergeTwoNoisyDegree_list(v1, r1, v2, r2):
    """
    This method is proposed to refine a noisy degree vector list.
        
    """
    
    userNum = len(v1)
    noisyDegree = np.zeros(len(v1))
    for i in range(userNum):
        noisyDegree[i] = mergeTwoNoisyDegree(v1[i], r1, v2[i], r2[i])
    return noisyDegree


def getVariance_list(degree_vector, epsilon):
    """
    This method is proposed to calculate the variance of a degree after perturbing.
    
    :param degree_vector : noisy degree vector
    :param epsilon : privacy budget
    
    :return variance : variance used to refine the degree vector
    """
            
    userNum = len(degree_vector)
    variance = np.zeros(userNum)
    p = np.exp(epsilon) / (1 + np.exp(epsilon))
    for i in range(userNum):
        variance[i] = userNum * ( 1/(16*(p-0.5)*(p-0.5)) - (degree_vector[i]/userNum-0.5)*(degree_vector[i]/userNum-0.5))
    return variance


def perturb_mat_and_degree(mat, epsilon, alpha):
    """
    This method is proposed to perturb the adjacency matrix and the degree
    vector. And then refine the result of noisy degree vector.
    
    :param mat : original adjacency matrix (numpy int matrix)
    :param epsilon : privacy budget
    :param alpha : anoptimized value to allocate the privacy budget
    
    :return pert_mat : perturbed adjacency matrix (numpy int matrix)
    :return pert_el : perturbed edgelist (list of dict)
    :return pert_d : perturbed degree vectors (list)
    """
    
    # allocate privacy budget
    epsilon_1 = alpha * epsilon
    epsilon_2 = (1 - alpha) * epsilon
    
    # perturb adjacency matrix
    pert_mat, pert_el = RABV.randomize_mat(mat, epsilon_1)
    
    # perturb degree vector
    degree_vector = np.sum(mat,axis = 1).ravel()
    p_d_v = (degree_vector + np.random.laplace(loc=0, scale = 2 / (epsilon_2), size = degree_vector.shape)).astype(np.int64)
    p_d_v[p_d_v < 1] = 1
    p_d_v[p_d_v > len(mat) - 1] = len(mat) - 1

    # refine degree vector
    d_abv = np.sum(pert_mat,axis = 1).ravel()
    p = np.exp(epsilon_1) / (1 + np.exp(epsilon_1))
    for node_id in range(len(d_abv)):
        d_abv[node_id] = (p-1) / (2*p-1) * len(mat) + d_abv[node_id] / (2*p-1);
    d_abv[d_abv < 0] = 0
    d_abv[d_abv > len(mat)] = len(mat)
    variance1 = 8.0 / pow(epsilon_2, 2)
    variance2 = getVariance_list(p_d_v, epsilon_1)
    pert_d = mergeTwoNoisyDegree_list(p_d_v, variance1, d_abv, variance2)
   
    return pert_mat, pert_el, pert_d


def LFGDPR(mat, epsilon):
    """
    This method is proposed in the paper
    Q. Ye, H. Hu, M. H. Au, X. Meng and X. Xiao, 
    "LF-GDPR: A Framework for Estimating Graph Metrics With 
    Local Differential Privacy," in IEEE TKDE, vol. 34, 
    no. 10, pp. 4905-4920, 1 Oct. 2022.
    
    :param mat : original adjacency matrix (numpy int matrix)
    :param epsilon : privacy budget
    
    :return pert_mat : perturbed adjacency matrix (numpy int matrix)
    :return pert_el : perturbed edgelist (list of dict)
    :return pert_d : perturbed degree vectors (list)
    """
    number_of_nodes = mat.shape[0]
    number_of_edges = np.sum(mat) // 2
    alpha = optimal_alpha(epsilon, number_of_edges, number_of_nodes)
    pert_mat, pert_el, pert_d = perturb_mat_and_degree(mat, epsilon, alpha)

    return pert_mat, pert_el, pert_d, alpha

