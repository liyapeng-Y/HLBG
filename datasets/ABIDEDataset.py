# -*- coding: utf-8 -*-
import os.path as osp
from os import listdir

import torch
from torch_geometric.data import InMemoryDataset
from tqdm import tqdm

from datasets.comm_utils import get_comm_index, get_dist_matrix
from datasets.read_data import read_comm_data


class ABIDEDataset(InMemoryDataset):
    def __init__(self, root, raw_name="filt_noglobal/raw", transform=None, pre_transform=None):
        self.root = root
        self.raw_name = raw_name
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, self.raw_name)

    @property
    def raw_file_names(self):
        if not osp.isdir(self.raw_dir):
            return []
        onlyfiles = [f for f in listdir(self.raw_dir) if osp.isfile(osp.join(self.raw_dir, f))]
        onlyfiles.sort()
        return onlyfiles

    @property
    def processed_dir(self) -> str:
        return self.root

    @property
    def processed_file_names(self):
        return "data.pt"

    def process(self):
        data_list = []

        dm, co = get_dist_matrix()
        ri = get_comm_index()

        for filename in tqdm(self.raw_file_names, desc="Processing data"):
            data_list.append(
                read_comm_data(self.raw_dir, filename, dm, co, ri, edge_num=30, pe_dim=30)
            )

        data_list = [elem for elem in data_list if elem is not None]

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        self.data, self.slices = self.collate(data_list)
        torch.save((self.data, self.slices), self.processed_paths[0])

    def __repr__(self):
        return f"{self.__class__.__name__}({len(self)})"
