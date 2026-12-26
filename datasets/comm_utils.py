# -*- coding: utf-8 -*-
import os
import pickle

import numpy as np
from pyreadr import pyreadr
import torch
import torch_geometric.utils as utils
from torch_scatter import scatter_add


def get_comm_index():
    path = os.path.join(os.path.dirname(__file__), "DICE_CPAC200_&_Yeo-7-liberal_res-1x1x1.pkl")
    with open(path, "rb") as handle:
        node_clus_map = pickle.load(handle)
    return list(node_clus_map.keys())


def get_dist_matrix():
    path = os.path.join(os.path.dirname(__file__), "craddock200.rda")
    result = pyreadr.read_r(path)
    df = result["craddock200"]
    coordinate = df.loc[:, "x.mni":"z.mni"]
    x = df["x.mni"]
    y = df["y.mni"]
    z = df["z.mni"]
    dist_matrix = np.ones((len(x), len(x)))
    for i in range(len(x)):
        for j in range(len(x)):
            coord_i = np.array([x[i], y[i], z[i]])
            coord_j = np.array([x[j], y[j], z[j]])
            dist_matrix[i, j] = np.sqrt(sum(np.power((coord_i - coord_j), 2)))
    return dist_matrix, coordinate


def get_community_graph(brain_graph, comm_index):
    num_communities = len(comm_index) - 1
    community_graph = np.zeros((num_communities, num_communities))

    for i in range(num_communities):
        for j in range(i + 1, num_communities):
            inter_community_edges = 0
            for node_i in range(comm_index[i], comm_index[i + 1]):
                for node_j in range(comm_index[j], comm_index[j + 1]):
                    if brain_graph.has_edge(node_i, node_j):
                        inter_community_edges += 1

            if inter_community_edges > 0:
                community_graph[i, j] = inter_community_edges
                community_graph[j, i] = inter_community_edges
    return community_graph


def rearrange_node(node_feature, rearranged_indices):
    node_feature_rearranged = node_feature[rearranged_indices, :]
    node_feature_rearranged = node_feature_rearranged[:, rearranged_indices]
    return node_feature_rearranged


def compute_pe(edge_index, num_nodes, pos_enc_dim):
    w0 = normalize_adj(edge_index, num_nodes=num_nodes).tocsc()
    w = w0
    vector = torch.zeros((num_nodes, pos_enc_dim))
    vector[:, 0] = torch.from_numpy(w0.diagonal())
    for i in range(pos_enc_dim - 1):
        w = w.dot(w0)
        vector[:, i + 1] = torch.from_numpy(w.diagonal())
    return vector.float()


def normalize_adj(edge_index, edge_weight=None, num_nodes=None):
    edge_index, edge_weight = utils.remove_self_loops(edge_index, edge_weight)
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
    num_nodes = utils.num_nodes.maybe_num_nodes(edge_index, num_nodes)
    row, _ = edge_index[0], edge_index[1]
    deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
    deg_inv = 1.0 / deg
    deg_inv.masked_fill_(deg_inv == float("inf"), 0)
    edge_weight = deg_inv[row] * edge_weight
    return utils.to_scipy_sparse_matrix(edge_index, edge_weight, num_nodes=num_nodes)


def normalize(matrix):
    min_val = matrix.min()
    max_val = matrix.max()
    return (matrix - min_val) / (max_val - min_val)


def keep_top_n_symmetric(matrix, n):
    for i in range(matrix.shape[0]):
        top_n_indices = np.argsort(matrix[i])[: -n - 1 : -1]
        for j in range(matrix.shape[1]):
            if j not in top_n_indices and matrix[i][j] != 0:
                matrix[i][j] = 0
                matrix[j][i] = 0
    return matrix


def reindex_edges_and_attrs(edge_indices, edge_attributes, comm_index):
    new_edge_indices = []
    new_edge_attrs = []
    for i, ei in enumerate(edge_indices):
        start = comm_index[i]
        new_edge_indices.append(ei - start)
        new_edge_attrs.append(edge_attributes[i])
    return new_edge_indices, new_edge_attrs


def get_comm_edge_index(comm_index, edge_index, edge_attr, num_nodes, pos_enc_dim):
    edge_indices = []
    edge_attributes = []
    pe = []
    deg = []
    for start, end in zip(comm_index, comm_index[1:]):
        node_set = torch.IntTensor(list(range(start, end)))
        sub_edge_index, sub_edge_attr = utils.subgraph(
            node_set,
            edge_index,
            edge_attr,
            num_nodes=num_nodes,
            return_edge_mask=False,
        )
        edge_indices.append(sub_edge_index)
        edge_attributes.append(sub_edge_attr)
        if sub_edge_index.numel() > 0:
            sub_edge_index = sub_edge_index - start
        sub_pe = compute_pe(sub_edge_index, len(node_set), pos_enc_dim)
        pe.append(sub_pe)
        sub_deg = utils.degree(sub_edge_index[0], len(node_set))
        deg.append(sub_deg)

    new_edge_indices, new_edge_attrs = reindex_edges_and_attrs(
        edge_indices, edge_attributes, comm_index
    )
    return (
        torch.cat(edge_indices, dim=1),
        torch.cat(edge_attributes, dim=0),
        torch.cat(pe, dim=0),
        torch.cat(deg, dim=0),
        new_edge_indices[0],
        new_edge_indices[1],
        new_edge_indices[2],
        new_edge_indices[3],
        new_edge_indices[4],
        new_edge_indices[5],
        new_edge_indices[6],
        new_edge_indices[7],
        new_edge_attrs[0],
        new_edge_attrs[1],
        new_edge_attrs[2],
        new_edge_attrs[3],
        new_edge_attrs[4],
        new_edge_attrs[5],
        new_edge_attrs[6],
        new_edge_attrs[7],
    )
