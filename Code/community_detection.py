from collections import defaultdict, deque
import numpy as np
import math
import copy


def louvain_communities(edgelist, pert_d = [], epsilon = 0):
    """
    This method is used to find communities using Louvain community detection algorithm. 
    We modify the source code in the networkx package, which can be accessed from 
    https://networkx.org/documentation/stable/_modules/networkx/algorithms/community/louvain.html.
    
    :param edgelist : the edgelist of a graph (list of dict)
    :param pert_d : perturbed degree vectors (list)
    :param epsilon : privacy budget
    
    :return q.pop() : a set of communities
    """
    d = louvain_partitions(edgelist, pert_d, epsilon)
    q = deque(d, maxlen=1)
    return q.pop()


def louvain_partitions(edgelist, pert_d, epsilon):
    """
    This method is used to find communities for each level of Louvain community detection algorithm. 
    
    :param edgelist : the edgelist of a graph (list of dict)
    :param pert_d : perturbed degree vectors (list)
    :param epsilon : privacy budget
    
    :return partition : a set of communities
    """
    
    number_of_nodes = len(edgelist)
    partition = [{u} for u in np.arange(number_of_nodes)]
   
    e_l = edgelist.copy()
    
    # Methods except LFGDPR
    if len(pert_d) == 0:
        m = sum([len(i) for i in e_l]) // 2  
        
    # LFGDPR    
    else:
        m = np.sum(pert_d) // 2
    if m == 0:
        yield [s.copy() for s in partition]
        return
    partition, inner_partition, improvement = _one_level(
        e_l, m, partition, pert_d, epsilon
    )

    improvement = True
    while improvement:

        yield [s.copy() for s in partition]

        if improvement == False:
            return
        # find communities to maximize modularity
        e_l, pert_d = _gen_graph(e_l, inner_partition, pert_d)
        
        # combine nodes in the same community as a supernode and construct a new graph
        partition, inner_partition, improvement = _one_level(
            e_l, m, partition, pert_d, epsilon
        )


def _one_level(e_l, m, partition, pert_d, epsilon):
    """
    This method is used to calculate one level of the partition tree.
    
    :param e_l : the edgelist of a graph (list of dict)
    :param m : number of edges
    :partition : a set of communities from the last round
    :param pert_d : perturbed degree vectors (list)
    :param epsilon : privacy budget
    
    :return partition : a set of communties for original nodes
    :return inner_partition : a set of communities for supernodes
    :return improvement : modularity gain
    """
    pert_d = np.array(pert_d)
    p = math.exp(epsilon) / (1 + math.exp(epsilon))
    
    # a set of communities from the last round
    gr = copy.deepcopy(partition)
    number_of_nodes = len(e_l)
    
    # each node and its corresponding community
    node2com = {u: i for i, u in enumerate(np.arange(number_of_nodes))}
    inner_partition = [{u} for u in np.arange(number_of_nodes)]
    
    
    if len(pert_d) == 0:
        Stot = [sum(i.values()) for i in e_l]
        degrees = dict(enumerate(Stot))
        
    nbrs = {u: {v: wt for v, wt in e_l[u].items() if v != u} for u in range(number_of_nodes)}

    rand_nodes = np.arange(number_of_nodes)

    nb_gain = 1
    nb_move = 0.01 * len(e_l) + 1
    improvement = False
    while nb_gain > 1e-5 and (len(pert_d) == 0 or nb_move > 0.01 * len(e_l)):

        nb_gain = 0
        nb_move = 0
        for u in rand_nodes:

            best_mod = 0
            best_com = node2com[u]
            weights2com = _neighbor_weights(nbrs[u], node2com)
            
            # calculate modularity loss
            if len(pert_d) == 0:
                degree = degrees[u]
                Stot[best_com] -= degree
                remove_cost = -weights2com[best_com] / m + ((Stot[best_com]) * degree) / (2 * m**2)

            else:
                degree = pert_d[u]

                weights2com_best_com = (weights2com[best_com] + (len(partition[best_com])-1) * (p-1))/ (2 * p - 1)
                if weights2com_best_com < 0:
                    weights2com_best_com = 0
                elif weights2com_best_com > len(partition[best_com]) - 1:
                    weights2com_best_com = len(partition[best_com]) - 1

                Stot_best_com = np.sum(pert_d[np.array(list(inner_partition[best_com]))])
                remove_cost = -weights2com_best_com / m + ((Stot_best_com - degree) * degree) / (2 * m**2)
                
            # calculate modularity gain
            for nbr_com, wt in weights2com.items():
                if len(pert_d) == 0:
                    gain = (remove_cost + wt / m - (Stot[nbr_com] * degree) / (2 * m**2))
                    # print(wt,Stot[nbr_com])
                else:
                    Stot_nbr_com = np.sum(pert_d[np.array(list(inner_partition[nbr_com]))])

                    weights2com_nbr_com = (wt + len(partition[nbr_com]) * (p-1))/ (2 * p - 1)
                    if weights2com_nbr_com < 0:
                        weights2com_nbr_com = 0
                    elif  weights2com_nbr_com > len(partition[nbr_com]):
                        weights2com_nbr_com = len(partition[nbr_com])

                    gain = (remove_cost + weights2com_nbr_com / m - (Stot_nbr_com * degree) / (2 * m**2))
                    
                if gain > best_mod:
                    best_mod = gain
                    best_com = nbr_com

            if len(pert_d) == 0:
                Stot[best_com] += degree
                
            # move node to another community
            if best_com != node2com[u]:
 
                com = gr[u]
                    

                partition[node2com[u]].difference_update(com)

                inner_partition[node2com[u]].remove(u)

                partition[best_com].update(com)

                inner_partition[best_com].add(u)

                improvement = True
                nb_gain += best_mod
                nb_move += 1
                node2com[u] = best_com

    partition = list(filter(len, partition))
    inner_partition = list(filter(len, inner_partition))

    return partition, inner_partition, improvement


def _neighbor_weights(nbrs, node2com):
    """
    This method is used to calculate the weights between node and its neighbor communities.
    
    :param nbrs : a dict of the neighbours and corresponding weight for each node
    :param node2com : each node and its corresponding community
    
    :return weights : the weights between each node and its neighbor communities
    """
    
    weights = defaultdict(float)
    for nbr, wt in nbrs.items():
        weights[node2com[nbr]] += wt
    return weights


def _gen_graph(e_l, partition, pert_d):
    """
    This method is used to generate a new graph based on the partition of a given graph.
    
    :param e_l : the edgelist of a graph (list of dict)
    :param partition : a set of communities
    :param pert_d : perturbed degree vectors (list)
    
    :return new_edgelist : the edgelist of the generated graph
    :return new_pert_d : the new perturbed degree vector in LFGDPR

    """
    
    new_pert_d = []
    g = np.zeros(len(e_l), dtype = "int")

    new_edgelist = [defaultdict(lambda: 0) for i in range(len(partition))]
    
    # add nodes into the new graph
    for group_id, groups in enumerate(partition):
        degree = 0
        for node in groups:
            g[node] = group_id
            if len(pert_d) != 0:
                degree += pert_d[node]
        if len(pert_d) != 0:
            new_pert_d.append(degree)
            
    # add edges and corresponding edges into the new graph
    for n_id, nei in enumerate(e_l):
        for nei_id, wt in nei.items():
            if n_id < nei_id:
                new_edgelist[g[n_id]][g[nei_id]] += wt
                new_edgelist[g[nei_id]][g[n_id]] += wt
            elif n_id == nei_id:
                new_edgelist[g[n_id]][g[nei_id]] += wt

    return new_edgelist, new_pert_d


