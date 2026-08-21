# Privacy-Preserving Community Detection: A Differentially Private Framework with Privacy Amplification

## Abstract
Community detection is important in various application domains, as it helps uncover underlying patterns and structures in large graphs. Recent studies have applied differential privacy to protect sensitive information about communities, but existing techniques either rely on a trusted central party or introduce excessive noise. We propose \emph{Shuffle-based Differentially Private Community Detection (SDPCD)}, a framework that uses privacy amplification via shuffling to achieve a favorable privacy-utility trade-off for community detection in undirected graphs. SDPCD uses a two-stage protocol: a first perturbation stage identifies community groups in a noisy graph, and a second independent perturbation stage produces the reports, which are shuffled and released. This separation enables a rigorous application of privacy amplification by shuffling. We prove two complementary guarantees: an unconditional pure $(\epsilon_{s1}+\epsilon_{s2},0)$-Edge DP baseline and a refined $(\epsilon_{s1}+\epsilon_{\mathrm{amp}},\delta)$-Edge DP bound obtained by proving a conditional Stage-2 DP guarantee for each fixed Stage-1 partition and then composing adaptively with Stage~1. Both guarantees are stated against the untrusted downstream analyst. Experiments on four real-world datasets show that SDPCD outperforms state-of-the-art differentially private community detection methods.

## Environment
Python = 3.8.8 \
Numpy = 1.23.4 \
Matplotlib = 3.3.4

## Installation
1. Clone the repository to your local machine:
```git clone https://www.github.com/Philosophy3290/SDPCD```
2. Change into the project directory:
```cd SDPCD/Code```

## Usage
To use the tool, simply run the following command:
```python Main.py [OPTIONS]```

| Option | Description | Default |
| --- | --- | --- |
| `--dataset` | Dataset Name | "Facebook" |
| `--k` | Minimum Group Size | 300 |
| `--delta` | Failure Factor &#948; | 1e-5 |
| `--runtimes` | Runtimes for each method with different epsilon values | 1 |
| `--epsilon` | Privacy Budget &#949; | [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]|
| `--metric` | Metrics for Evaluating Utility | "Modularity"|


Here's an example of how to use the tool to evaluate the modularity of generate communities for Facebook dataset 10 times with $k$ = 200 and $\delta$ = 1e-6 when $\epsilon \in$ [0.1, 0.2, 0.3, 0.4, 0.5].

```python Main.py --dataset Facebook --k 200 --delta 1e-6 --epsilon 0.1 0.2 0.3 0.4 0.5 --runtimes 10 --metric Modularity```

The statistics results of modularity, ARI, AMI, and runtime are recorded in "SDPCD/Statistics". The comparison plots of modularity, ARI, AMI, and runtime are showed in "SDPCD/Img". You could also add .txt file to "SDPCD/Dataset" to run experiments on any graphs.
