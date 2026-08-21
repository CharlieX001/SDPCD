from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def relative_error(predict, real):
    """
    This method is used to calculate the relative error by given the predict value
    and the groud truth.
    
    :param predict : predict value
    :param real : ground truth
    
    :return re : relative error
    """
    
    re = abs(predict - real) / real
    return re


def ARI(true_group, pred_group):
    """
    This method is used to calculate the Adjusted Random Index (ARI) by give two 
    clusters.
    
    :param true_group : a set of communities from the original graph
    :param pred_group : a set of communities from the perturbed graph
    
    :return ari : Adjusted Random Index (ARI) of two sets of communities
    """
    true = [
        x[1]
        for x in sorted(
            [
                (node, nid)
                for nid, cluster in enumerate(true_group)
                for node in cluster
            ],
            key=lambda x: x[0],
        )
    ]

    pred = [
        x[1]
        for x in sorted(
            [
                (node, nid)
                for nid, cluster in enumerate(pred_group)
                for node in cluster
            ],
            key=lambda x: x[0],
        )
    ]
    ari = adjusted_rand_score(true, pred)
    return ari

def AMI(true_group, pred_group):
    """
    This method is used to calculate the Adjusted Mutual Index (AMI) by give two 
    clusters.
    
    :param true_group : a set of communities from the original graph
    :param pred_group : a set of communities from the perturbed graph
    
    :return ami : Adjusted Mutual Index (AMI) of two sets of communities
    """
    true = [
        x[1]
        for x in sorted(
            [
                (node, nid)
                for nid, cluster in enumerate(true_group)
                for node in cluster
            ],
            key=lambda x: x[0],
        )
    ]

    pred = [
        x[1]
        for x in sorted(
            [
                (node, nid)
                for nid, cluster in enumerate(pred_group)
                for node in cluster
            ],
            key=lambda x: x[0],
        )
    ]
    ami = adjusted_mutual_info_score(true, pred)
    return ami


def modularity(mat, groups): 
    """
    This method is used to calculate the modularity of a graph by given a set of communities.
    
    :param mat : original adjacency matrix (numpy int matrix)
    :param groups : a set of communities
    
    :return mod : modularity result
    """
    groups = [np.array(list(i)) for i in groups]
    mod = 0
    m = np.sum(mat) // 2
    
    for group in tqdm(groups):
        l_mat = mat[group,:]
        d = np.sum(l_mat)
        l_mat = l_mat[:,group]
        l_c = np.sum(l_mat) // 2
        mod += l_c / (m) - pow((d / (2*m)), 2)
    return mod


def metrics_result(mat, groups, mod, pert_groups):
    """
    This method is used to return the modularity, ARI, and AMI result of the generated communities.
    
    :param mat : original adjacency matrix (numpy int matrix)
    :param groups : a set of communities of the original graph
    :param mod : modularity from the original graph
    :param pert_groups : a set of communities from the generated graph
    
    
    :return mod : modularity result
    :return ari : Adjusted Random Index (ARI) of two sets of communities
    :return ami : Adjusted Mutual Index (AMI) of two sets of communities
    """
    m = relative_error(modularity(mat,  pert_groups), mod)

    ari = ARI(groups, pert_groups)

    ami = AMI(groups, pert_groups)

    return m, ari, ami


def plt_metric(epsilon_list, metric_list,label_name, c, m, ls):
    """
    This method is used to plot a single line for a metric under one method with
    different privacy budget values.
    """

    plt.plot(epsilon_list, [np.mean(i) for i in metric_list], color=c, marker = m, label=label_name, linewidth=3, linestyle = ls, markersize = 8)
    plt.errorbar(epsilon_list, [np.mean(i) for i in metric_list], yerr = [np.std(i) for i in metric_list], fmt =m, color = c)



def plot_utility(epsilon_list,m_l,lf_l, rabv_l,ldpg_l, ldp_l, label_name, graph_label):
    """
    This method is used to plot the utility of SDPCD compared to all other baselines.
    """
    w, h = plt.figaspect(0.7)
    f, ax1 = plt.subplots(1, figsize=(w, h))
    
    ##################################################################################################
    plt_metric(epsilon_list, m_l,"SDPCD", "#2878b5", 'o', "-")
    plt_metric(epsilon_list, rabv_l,"RABV", "#9ac9db", 'v', ":")
    plt_metric(epsilon_list, lf_l,"LFGDPR", "#f8ac8c", '*', "-.")
    plt_metric(epsilon_list, ldpg_l,"LDPGen", "#c82423", 's', "-")
    plt_metric(epsilon_list, ldp_l,"LouvainDP", "#ff8884", 'p', "--")
    ##################################################################################################
    min_value = min(min([min(i) for i in m_l]), min([min(i) for i in lf_l]), min([min(i) for i in rabv_l]), min([min(i) for i in ldpg_l]), min([min(i) for i in ldp_l]))
    max_value = max(max([max(i) for i in m_l]), max([max(i) for i in lf_l]), max([max(i) for i in rabv_l]), max([max(i) for i in ldpg_l]), min([max(i) for i in ldp_l]))
    plt.xticks(fontsize=22) 
    plt.yticks(fontsize=22)
    plt.xlabel("Privacy Budget "+str(chr(949)), fontsize=22)

    if label_name == "ARI" or label_name == "AMI":
        plt.ylabel(label_name, fontsize=20)
    elif label_name == "Runtime":
        plt.ylabel("Runtime(s) for Getting Perturbed Data", fontsize=22)
    elif label_name == "Runtime_c":
        plt.ylabel("Runtime(s) for Community Detection", fontsize=22)
    else:
        plt.ylabel("RE of " + label_name, fontsize=22)
    plt.xlim(-0.1 + min(epsilon_list), 0.1 + max(epsilon_list))
    
    if label_name == "ARI" or label_name == "AMI":
        plt.legend(loc="best")
        if label_name == "ARI":
            plt.ylim(-0.02 + min_value, 0.02 + max_value)
        else:
            plt.ylim(-0.02 + min_value, 0.02 + max_value)
    else:
        plt.legend(loc="best")
        plt.ylim(-0.02 + min_value, 0.02 + max_value)
    leg = plt.gca().get_legend()
    ltext = leg.get_texts()
    plt.setp(ltext, fontsize=18)
    ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    ax1.yaxis.set_major_locator(plt.MultipleLocator(0.1))
    plt.savefig("..//Img//" + graph_label + "//" + label_name + ".pdf", format = "pdf", bbox_inches='tight')
    plt.show()


def plot_ablation_study(epsilon_list, m_l, wn_l, wg_l, label_name, graph_label):
    """
    This method is used to plot the utility of SDPCD compared to two variants.
    """
    
    w, h = plt.figaspect(0.7)
    f, ax1 = plt.subplots(1, figsize=(w, h))
    
    ##################################################################################################
    plt_metric(epsilon_list, m_l,"SDPCD", "#2878b5", 'o', "-")
    plt_metric(epsilon_list, wn_l,"SDPCD(w/o n)", "skyblue", 'v', "--")
    plt_metric(epsilon_list, wg_l,"SDPCD(w/o g)", "violet", '*', "-.")
    ##################################################################################################

    plt.xticks(fontsize=22) 
    plt.yticks(fontsize=22)
    plt.xlabel("Privacy Budget "+str(chr(949)), fontsize=22)

    if label_name == "ARI" or label_name == "AMI":
        plt.ylabel(label_name, fontsize=20)
    elif label_name == "Runtime":
        plt.ylabel("Runtime(s) for Getting Perturbed Data", fontsize=22)
    elif label_name == "Runtime_c":
        plt.ylabel("Runtime(s) for Community Detection", fontsize=22)
    else:
        plt.ylabel("RE of " + label_name, fontsize=22)
    plt.xlim(-0.1 + min(epsilon_list), 0.1 + max(epsilon_list))
    plt.ylim(-0.02, 1.05)
    if label_name == "ARI" or label_name == "AMI":
        plt.legend(loc="best")
    else:
        plt.legend(loc="best")
    leg = plt.gca().get_legend()
    ltext = leg.get_texts()
    plt.setp(ltext, fontsize=22)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    ax1.yaxis.set_major_locator(plt.MultipleLocator(0.1))
    plt.savefig("..//Img//" + graph_label +"//AblationStudy_" + label_name + ".pdf", format = "pdf", bbox_inches='tight')
    plt.show()



def plot_parameter_study_different_dataset(k_list, f_l, g_l, label_name, graph_label, epsilon):
    """
    This method is used to show the parameter study of k with different datasets.
    """
    w, h = plt.figaspect(0.7)
    f, ax1 = plt.subplots(1, figsize=(w, h))
    
    ##################################################################################################
    plt_metric(k_list, f_l,"Facebook", "#f9766e", 'o', "-")
    plt_metric(k_list, g_l,"Government", "#00bfc4", '*', "-.")
    ##################################################################################################

    plt.xticks(fontsize=18) 
    plt.yticks(fontsize=18)
    plt.xlabel("Group Size k", fontsize=18)
       
    if label_name == "ARI" or label_name == "AMI":
        plt.ylabel(label_name, fontsize=18)
    elif label_name == "Runtime":
        plt.ylabel("Runtime(s) for Getting Perturbed Data", fontsize=18)
    elif label_name == "Runtime_c":
        plt.ylabel("Runtime(s) for Community Detection", fontsize=18)
    else:
        plt.ylabel("RE of " + label_name, fontsize=18)
    plt.xlim(90, 1010)
    plt.ylim(-0.02, 1.15)
       
    plt.legend(loc="best")
    leg = plt.gca().get_legend()
    ltext = leg.get_texts()
    plt.setp(ltext, fontsize=18)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    ax1.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    plt.savefig("..//Img//ParameterStudy//"+ graph_label+ "_" + label_name+ "_" + str(epsilon) + ".pdf", format = "pdf",bbox_inches='tight')
    plt.show()
    
def plot_parameter_study_different_epsilon(k_list, ep1, ep2, ep3, ep4, label_name, graph_label):
    """
    This method is used to show the parameter study of k with different epsilon values.
    """
    
    w, h = plt.figaspect(0.7)
    f, ax1 = plt.subplots(1, figsize=(w, h))
    
    ##################################################################################################
    plt_metric(k_list, ep1, str(chr(949)) + "= 0.25", "#8ECFC9", 'o', "-")
    plt_metric(k_list, ep2, str(chr(949)) + "= 0.5", "#FFBE7A", 'v', "-.")
    plt_metric(k_list, ep3, str(chr(949)) + "= 0.75", "#FA7F6F", '*', "--")
    plt_metric(k_list, ep4, str(chr(949)) + "= 1.0", "#82B0D2", 'p', ":")
    ##################################################################################################

    plt.xticks(fontsize=18) 
    plt.yticks(fontsize=18)
    plt.xlabel("Group Size k", fontsize=18)
       
    if label_name == "ARI" or label_name == "AMI":
        plt.ylabel(label_name, fontsize=18)
    elif label_name == "Runtime":
        plt.ylabel("Runtime(s) for Getting Perturbed Data", fontsize=18)
    elif label_name == "Runtime_c":
        plt.ylabel("Runtime(s) for Community Detection", fontsize=18)
    else:
        plt.ylabel("RE of " + label_name, fontsize=18)
    plt.xlim(90, 1010)
    plt.ylim(-0.02, 1.15)
       
    plt.legend(loc="best", ncol = 4)
    leg = plt.gca().get_legend()
    ltext = leg.get_texts()
    plt.setp(ltext, fontsize=13)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    ax1.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    plt.savefig("..//Img//ParameterStudy//"+ graph_label+ "_" + label_name+ ".pdf", format = "pdf",bbox_inches='tight')
    plt.show()