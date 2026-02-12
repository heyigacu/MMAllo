
import os
import torch
import dgl
import pandas as pd
import numpy as np
import ast
from torch.utils.data import Dataset
from feature import load_all_morgans, load_all_dgl_graphs
import ast

class ProtSiteDataset(Dataset):
    def __init__(self, csv_path='dataset/ASD_AS/ASD_AS.csv', 
                 protein_graph_dir='dataset/public/dgl', 
                 max_prot_residues=1500, 
                 predict=False,
                 protein_column='UniprotID',
                 ):
        self.df = pd.read_csv(csv_path, sep='\t')
        self.prot_graph_dict = load_all_dgl_graphs(csv_path, protein_column, protein_graph_dir)
        self.max_prot_residues = max_prot_residues
        self.predict = predict
        self.protein_column = protein_column
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prot_graph = self.prot_graph_dict[row[self.protein_column]]
        protein_length = prot_graph.num_nodes()

        if not self.predict:
            label = torch.from_numpy(np.asarray([int(i)-1 for i in row['Positive_Label'].split('_')],dtype=int))
            label_padded = torch.zeros(self.max_prot_residues, dtype=torch.float32)
            label_padded[label] = 1
        else:
            label_padded = torch.zeros(self.max_prot_residues, dtype=torch.long)
        mask_prot = torch.zeros(self.max_prot_residues, dtype=torch.bool)
        mask_prot[:protein_length] = True
        return prot_graph, label_padded, mask_prot

def collate_fn(batch):
    prot_graphs, labels_padded, mask_prots = zip(*batch)
    prot_graphs = dgl.batch(prot_graphs)
    labels_padded = torch.stack(labels_padded, dim=0)
    mask_prots = torch.stack(mask_prots, dim=0)
    return prot_graphs, labels_padded, mask_prots



class LigProtSiteDataset(Dataset):
    def __init__(self, csv_path='dataset/AlloBench/AlloBench_processed.csv', 
                 ligand_column='modulator_alias',
                 lig_fp_dir='dataset/AlloBench/ligand/morgan',
                 protein_graph_dir='dataset/AlloBench/protein/af3_esm2t6_10_graph', 
                 protein_column='pdb_uniprot',
                 max_prot_residues=1500, 
                 predict=False,

                 ):
        self.df = pd.read_csv(csv_path, sep='\t')
        self.lig_fp_dict = load_all_morgans(csv_path, ligand_column, lig_fp_dir)
        self.prot_graph_dict = load_all_dgl_graphs(csv_path, protein_column, protein_graph_dir)
        self.max_prot_residues = max_prot_residues
        self.predict = predict
        self.protein_column = protein_column
        self.ligand_column = ligand_column
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        lig_fp = torch.from_numpy(self.lig_fp_dict[row[self.ligand_column]]).float()
        prot_graph = self.prot_graph_dict[row[self.protein_column]]
        protein_length = prot_graph.num_nodes()
        if not self.predict:
            label = torch.from_numpy(np.array([int(i)-1 for i in ast.literal_eval(row['allosteric_site_resid'])],dtype=int))
            label_padded = torch.zeros(self.max_prot_residues, dtype=torch.float32)
            label_padded[label] = 1
        else:
            label_padded = torch.zeros(self.max_prot_residues, dtype=torch.long)
        mask_prot = torch.zeros(self.max_prot_residues, dtype=torch.bool)
        mask_prot[:protein_length] = True
        return lig_fp, prot_graph, label_padded, mask_prot

def collate_fn_bind(batch):
    lig_fps, prot_graphs, labels_padded, mask_prots = zip(*batch)
    lig_fps = torch.stack(lig_fps, dim=0)
    prot_graphs = dgl.batch(prot_graphs)
    labels_padded = torch.stack(labels_padded, dim=0)
    mask_prots = torch.stack(mask_prots, dim=0)
    return lig_fps, prot_graphs, labels_padded, mask_prots



class MutProtSiteDataset(Dataset):
    def __init__(self, csv_path='dataset/AM/AM_processed.csv', 
                 protein_graph_dir='dataset/AM/protein/af3_esm2t6_8_graph', 
                 protein_column='mut_name', 
                 max_prot_residues=1500, 
                 predict=False,
                 ):
        self.df = pd.read_csv(csv_path, sep='\t')
        print(self.df['label'].value_counts())
        self.prot_graph_dict = load_all_dgl_graphs(csv_path, protein_column, protein_graph_dir)
        self.max_prot_residues = max_prot_residues
        self.predict = predict
        self.protein_column = protein_column
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prot_graph = self.prot_graph_dict[row[self.protein_column]]
        protein_length = prot_graph.num_nodes()
        site = int(row['mut_name'].split('_')[1][1:-1]) - 1
        site = torch.tensor([site], dtype=torch.long)
        if not self.predict:
            label = torch.tensor(float(row['label']), dtype=torch.float32)
        else:
            label = torch.tensor(0.5, dtype=torch.float32)
        mask_prot = torch.zeros(self.max_prot_residues, dtype=torch.bool)
        mask_prot[:protein_length] = True
        return prot_graph, site, label, mask_prot

def collate_fn_mut(batch):
    prot_graphs,  sites, labels,mask_prots = zip(*batch)
    prot_graphs = dgl.batch(prot_graphs)
    sites = torch.stack(sites, dim=0)
    labels = torch.stack(labels, dim=0)
    mask_prots = torch.stack(mask_prots, dim=0)
    return prot_graphs, sites,  labels, mask_prots
