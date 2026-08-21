import time
import SDPCD
import RABV
import LFGDPR
import LDPGen
import community_detection
import Metric
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import LouvainDP
import argparse


def get_number_of_nodes(file_name):
    """
    This method is used to identify the number of nodes from a file. The node_id
    should be preprocessed to value from 0 to n-1.
   
    :param file_name : the path of the connectivity information of graph
    
    :return n : number of nodes
    """
    n = 0
    file = open(file_name,'r')
    for edge in file.readlines():
        edge.replace("\n", "")
        i, j = edge.split(" ")
        if int(i) > n:
            n = int(i)
        if int(j) > n:
            n = int(j)
    file.close()
    n += 1
    return n

def read_from_txt(file_name):
    """
    This method is used to read graphs from a file and gets its adjacency matrix.
   
    :param file_name : the path of the connectivity information of graph
   
    :return mat : original adjacency matrix (numpy int matrix)
    """
    n = get_number_of_nodes(file_name)
    mat = np.zeros((n, n), dtype = "int")
    file = open(file_name,'r')
    for edge in file.readlines():
        edge.replace("\n", "")
        i, j = edge.split(" ")
        mat[int(i), int(j)] = 1 
        mat[int(j), int(i)] = 1
    file.close()
    return mat

def write_file(graph_label, method, m, ari, ami, time_pert, time_cd):
    """
    This method is used to write results to files.
   
    :param graph_label : graph name
    :param method : method name
    :param m : modularity result
    :param ari : ari result
    :param ami : ami result
    :param time_pert : time for getting perturbed data
    :param time_cd : time for community detection

    """
    f = open("..//Statistics//" + graph_label+"//"+method+".txt","w")
    f.write(str(m))
    f.write("\n")
    f.write(str(ari))
    f.write("\n")
    f.write(str(ami))
    f.write("\n")
    f.write(str(time_pert))
    f.write("\n")
    f.write(str(time_cd))
    f.write("\n")
    f.close()
    
    
def from_mat_to_edgelist(mat):
    """
    This method is used to change an adjacency matrix to an edgelist
    
    :param mat: original adjacency matrix (numpy int matrix)

    :return edgelist : original edgelist (list of dict)

    """
    edgelist = [defaultdict(lambda: 0) for i in range(mat.shape[0])]
    for i in tqdm(range(mat.shape[0])):
        for j in range(i + 1, mat.shape[1]):
            if mat[i][j] == 1:
                edgelist[i][j] += 1
                edgelist[j][i] += 1
    return edgelist


def metrics_of_one_method(mat, groups, mod, epsilon_list, method, k, delta, run_times, graph_label):
    """
    This method is used to get all metric results for one method with different epsilon values.
    
    :param mat: original adjacency matrix (numpy int matrix)
    :param groups : a set of communities from the original graph
    :param mode : modularity of the original graph
    :param epsilon_list : a set of epsilon values
    :param method : method name
    :param k : minimum group size
    :param delta : failure factor
    :param run_times : number of runtimes 
    :param graph_label : graph name
    
    :return m_list : list of modularity values with differen epsilons
    :return ari_list : list of ari values with differen epsilons
    :return ami_list : list of ami values with differen epsilons
    :return time_pert_list : list of times for getting perturbed data with differen epsilons
    :return time_cd_list : list of times for community detection with differen epsilons
    """
    m_list = []
    ari_list = []
    ami_list = []
    time_pert_list = []
    time_cd_list = []
    for epsilon in epsilon_list:
        m_for_one_turn = []
        ari_for_one_turn = []
        ami_for_one_turn = []
        time_pert_for_one_turn = []
        time_cd_for_one_turn = []
        
        for run_time in range(run_times):
            print("Epsilon:", epsilon, "Method:", method, "RunTime", run_time)
            time_pert_s = time.time()
            if method == "SDPCD":
                pert_edgelist = SDPCD.SDPCD(mat, epsilon, k, delta)
                
            elif method == "RABV":
                _, pert_edgelist = RABV.randomize_mat(mat, epsilon)
                
                
            elif method == "SDPCD_won":
                pert_edgelist = SDPCD.SDPCD_without_noise(mat, k)
                
            elif method == "SDPCD_wog":
                pert_edgelist = SDPCD.SDPCD_without_group(mat, epsilon, delta)

            elif method == "LFGDPR":
                _, pert_edgelist, pert_d, alpha = LFGDPR.LFGDPR(mat, epsilon)

            elif method == "LDPGen":
                pert_edgelist = LDPGen.LDPGen(mat, epsilon)
                
            elif method == "LouvainDP":
                pert_edgelist, partition = LouvainDP.LouvainDP(mat, 8, epsilon)

            time_pert_e = time.time()
            
            if  method == "LFGDPR":
                pert_group = community_detection.louvain_communities(pert_edgelist, pert_d, alpha * epsilon)
            elif method == "LouvainDP":
                pert_partition = community_detection.louvain_communities(pert_edgelist)
                pert_group = LouvainDP.from_com_to_group(pert_partition, partition)
            else:
                pert_group = community_detection.louvain_communities(pert_edgelist)
                # print([len(i) for i in pert_group])
                
                # print(pert_group)
                
            time_cd = time.time()
            print("Running time for Perturbing", time_pert_e - time_pert_s)
            print("Running time for Community Detection", time_cd - time_pert_e)
            m, ari, ami = Metric.metrics_result(mat, groups, mod, pert_group)
            m_for_one_turn.append(m)
            ari_for_one_turn.append(ari)
            ami_for_one_turn.append(ami)
            time_pert_for_one_turn.append(time_pert_e - time_pert_s)
            time_cd_for_one_turn.append(time_cd - time_pert_e)

        m_list.append(m_for_one_turn)
        ari_list.append(ari_for_one_turn)
        ami_list.append(ami_for_one_turn)
        time_pert_list.append(time_pert_for_one_turn)
        time_cd_list.append(time_cd_for_one_turn)
    return m_list, ari_list, ami_list, time_pert_list, time_cd_list


def parameter_study(G, k_list, epsilon, delta, run_times):
    """
    This method is used to experimentally study how k effects the utility.
    :param G : original graph
    :param k_list : list of k values
    :param epsilon : privacy budget
    :param delta : failure factor
    :param run_times : number of runtimes 

    """
    mat = G[0]
    edgelist = from_mat_to_edgelist(mat)
    groups = community_detection.louvain_communities(edgelist)
    print("Getting groups")
    mod = Metric.modularity(mat, groups)
    print("Modularity:", mod)
    m_list = []
    ari_list = []
    ami_list = []
    for k in k_list:
        m_for_one_turn = []
        ari_for_one_turn = []
        ami_for_one_turn = []
        for run_time in range(run_times):
            print("k value:", k, "run_time:", run_time, "epsilon", epsilon)
            pert_edgelist = SDPCD.SDPCD(mat, epsilon, k, delta)
            pert_group = community_detection.louvain_communities(pert_edgelist)
            m, ari, ami = Metric.metrics_result(mat, groups, mod, pert_group)
            m_for_one_turn.append(m)
            ari_for_one_turn.append(ari)
            ami_for_one_turn.append(ami)
        m_list.append(m_for_one_turn)
        ari_list.append(ari_for_one_turn)
        ami_list.append(ami_for_one_turn)
    f = open("..//Statistics//ParameterStudy//"+G[1]+"_"+str(epsilon)+".txt","w")
    f.write(str(m_list))
    f.write("\n")
    f.write(str(ari_list))
    f.write("\n")
    f.write(str(ami_list))
    f.write("\n")
    f.close()
    Metric.plot_parameter_study(k_list, m_list, "Modularity", G[1])
    Metric.plot_parameter_study(k_list, ari_list, "ARI", G[1])
    Metric.plot_parameter_study(k_list, ami_list, "AMI", G[1])



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='SDPCD')
    parser.add_argument('--dataset', type = str, default='Facebook', help = "Dataset name. It could be selected from ['Facebook', 'Government', 'AstroPh', 'Enron']")
    parser.add_argument('--k', type = int, default = 300, help = "Minimum group size")
    parser.add_argument('--delta', type = float, default = 1e-5, help = "Failure factor")
    parser.add_argument('--runtimes', type = int, default = 1, help = "Runtimes")
    parser.add_argument('--epsilon', type = float, default = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0], nargs = "+", metavar = "F", help = "Epsilon list")
    parser.add_argument('--metric', type = str, default = "Modularity", help = "Evaluate the utility of the communities. It could be selected from ['Modularity', 'ARI', 'AMI']")
    args = parser.parse_args()
    
    G_id = args.dataset
    k = args.k
    delta = args.delta
    run_times = args.runtimes
    epsilon_list = args.epsilon
    metric = args.metric

    G = (read_from_txt("..//Dataset//" + G_id + ".txt"), G_id)
    mat = G[0]
    
    edgelist = from_mat_to_edgelist(mat)
    groups = community_detection.louvain_communities(edgelist)

    mod = Metric.modularity(mat, groups)

    # m_ldp, ari_ldp ,ami_ldp ,time_ldp, time_c_ldp = metrics_of_one_method(mat, groups, mod, epsilon_list, "LouvainDP", k, delta, run_times,G[1])

    m_shuffle, ari_shuffle, ami_shuffle,time_shuffle,time_c_shuffle = metrics_of_one_method(mat, groups, mod, epsilon_list, "SDPCD", k, delta, run_times,G[1])
    print(m_shuffle, ari_shuffle, ami_shuffle)

    # m_rabv, ari_rabv, ami_rabv, time_rabv, time_c_rabv  = metrics_of_one_method(mat, groups, mod, epsilon_list, "RABV", k, delta, run_times,G[1])

    # m_wn, ari_wn, ami_wn,time_wn,time_c_wn = metrics_of_one_method(mat, groups, mod, epsilon_list, "SDPCD_won", k, delta, run_times,G[1])
    
    # m_wg, ari_wg, ami_wg,time_wg,time_c_wg = metrics_of_one_method(mat, groups, mod, epsilon_list, "SDPCD_wog", k, delta, run_times,G[1])
           
    # m_ldpg, ari_ldpg, ami_ldpg,time_ldpg,time_c_ldpg = metrics_of_one_method(mat, groups, mod, epsilon_list, "LDPGen", k, delta, run_times,G[1])

    # m_lf, ari_lf ,ami_lf ,time_lf,time_c_lf = metrics_of_one_method(mat, groups, mod, epsilon_list, "LFGDPR", k, delta, run_times,G[1])

    # Metric.plot_utility(epsilon_list, m_shuffle,  m_lf, m_rabv, m_ldpg, m_ldp, metric,G[1])



