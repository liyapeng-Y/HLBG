"""
From https://github.com/vlukiyanov/pt-dec
"""

from typing import Tuple

import torch
import torch.nn as nn

from .cluster import ClusterAssignment


class DEC(nn.Module):
    def __init__(
        self,
        cluster_number: int,
        hidden_dimension: int,
        encoder: torch.nn.Module,
        alpha: float = 1.0,
        orthogonal: bool = True,
        freeze_center: bool = True,
        project_assignment: bool = True,
    ):
        """
        Deep Embedded Clustering (DEC) readout module.

        :param cluster_number: number of clusters
        :param hidden_dimension: hidden dimension, output of the encoder
        :param encoder: encoder to use
        :param alpha: parameter representing the degrees of freedom in the t-distribution, default 1.0
        """
        super().__init__()
        self.encoder = encoder
        self.hidden_dimension = hidden_dimension
        self.cluster_number = cluster_number
        self.alpha = alpha
        self.assignment = ClusterAssignment(
            cluster_number,
            self.hidden_dimension,
            alpha,
            orthogonal=orthogonal,
            freeze_center=freeze_center,
            project_assignment=project_assignment,
        )
        self.loss_fn = nn.KLDivLoss(reduction="sum")

    def forward(self, batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the cluster-pooled node representations and soft assignments.

        :param batch: [batch_size, node_num, hidden_dimension] FloatTensor
        :return: (node_repr [batch_size, cluster_number, hidden_dimension],
                  assignment [batch_size, node_num, cluster_number])
        """
        batch_size, node_num, _ = batch.shape

        flattened_batch = batch.view(batch_size, -1)
        encoded = self.encoder(flattened_batch)
        encoded = encoded.view(batch_size * node_num, -1)

        assignment = self.assignment(encoded)
        assignment = assignment.view(batch_size, node_num, -1)
        encoded = encoded.view(batch_size, node_num, -1)

        node_repr = torch.bmm(assignment.transpose(1, 2), encoded)
        return node_repr, assignment

    def target_distribution(self, batch: torch.Tensor) -> torch.Tensor:
        """Compute the target distribution p_ij given soft assignments q_ij."""
        weight = (batch ** 2) / torch.sum(batch, 0)
        return (weight.t() / torch.sum(weight, 1)).t()

    def loss(self, assignment: torch.Tensor) -> torch.Tensor:
        flattened_assignment = assignment.view(-1, assignment.size(-1))
        target = self.target_distribution(flattened_assignment).detach()
        return self.loss_fn(flattened_assignment.log(), target) / flattened_assignment.size(0)

    def get_cluster_centers(self) -> torch.Tensor:
        """Get the cluster centers."""
        return self.assignment.get_cluster_centers()
