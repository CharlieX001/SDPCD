import math	
import random
import numpy as np
from collections import defaultdict
from tqdm import tqdm

	
def randomize_mat(mat, epsilon):
    """
    This method is proposed in the paper
    Q. Ye, H. Hu, M. H. Au, X. Meng and X. Xiao, 
    "LF-GDPR: A Framework for Estimating Graph Metrics With 
    Local Differential Privacy," in IEEE TKDE, vol. 34, 
    no. 10, pp. 4905-4920, 1 Oct. 2022.

    :param mat : original adjacency matrix (numpy int matrix)
    :param epsilon : privacy budget
 
    :return pert_mat : perturbed adjacency matrix (numpy int matrix)
    :return pert_edgelist : perturbed edgelist (list of dict)
    """
    # compute random response probability
    p = math.exp(epsilon) / (1 + math.exp(epsilon))
    
    # get the matrix shape
    (M, N) = mat.shape
    
    # initialise the new perturbed adj matrix
    pert_mat = np.zeros((M,N), dtype = 'int')
    
    # initialise the new perturbed edgelist
    pert_edgelist = [defaultdict(lambda: 0) for i in range(N)]
    
    # record the number of edges in perturbed graph
    pert_edge = 0
    
    
    for i in tqdm(range(M), position = 0):
        for j in range(i + 1, N):
            thre = random.random()
            # flip zeros or maintain ones
            if ((thre > p and mat.item((i,j)) == 0) or (thre <= p and mat.item((i,j)) == 1)):
                
                # count the number of noisy edges
                if mat.item((i,j)) == 0:
                    pert_edge += 1
                
                # assign noisy edges into perturbed adj matrix and edgelist
                pert_mat[i,j], pert_mat[j,i] = 1, 1
                pert_edgelist[i][j] += 1
                pert_edgelist[j][i] += 1

    return pert_mat, pert_edgelist    
     