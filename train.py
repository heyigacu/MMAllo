import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import collate_fn_bind, collate_fn_mut
from sklearn.metrics import average_precision_score, matthews_corrcoef, accuracy_score
from model import *
from model_ablation import *
from dataset import LigProtSiteDataset, MutProtSiteDataset
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.model_selection import GroupKFold


def train_MMAlloBind(pdb_db='af3', distance_cutoff=10, plm_model_name='esm2t6', task_name='AlloBench'):
    save_name = f'{pdb_db}_{plm_model_name}_{distance_cutoff}'
    if plm_model_name == 'esm2t6': plm_dim =320
    elif plm_model_name == 'ankh': plm_dim =1536
    elif plm_model_name == 'onehot': plm_dim =20
    save_dir = f"pretrained/{task_name}/{save_name}"
    os.makedirs(save_dir, exist_ok=True)
    batch_size, hidden_dim = 12, 512
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(f'dataset/{task_name}/{task_name}_processed.csv', sep='\t')
    groups = df['pdb_uniprot'].values
    full_dataset = LigProtSiteDataset(protein_graph_dir=f'dataset/{task_name}/protein/{save_name}_graph')
    gkf = GroupKFold(n_splits=5)
    for fold,(train_idx,val_idx) in enumerate(gkf.split(df, groups=groups)):
        model = MMAlloBind(in_dim_dict={'prot_plm':plm_dim, 'lig_fp':1024, 'prot_edge':15}, hidden_dim=hidden_dim).to(device)
        train_dataset = Subset(full_dataset, train_idx)
        val_dataset = Subset(full_dataset, val_idx)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn_bind)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn_bind)     
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = nn.BCEWithLogitsLoss(reduction='none')
        best_aupr, wait, patience = 0., 0, 10
        for epoch in range(1, 101):
            # ---------- train ----------
            model.train(); train_loss = 0.
            for lig_fp, prot_graph, labels, mask_prot in train_loader:
                lig_fp, prot_graph, labels, mask_prot =  lig_fp.to(device), prot_graph.to(device), labels.to(device), mask_prot.to(device)
                logits = model(lig_fp, prot_graph, mask_prot).squeeze(-1)
                loss = (criterion(logits, labels) * mask_prot).sum() / mask_prot.sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            # ---------- validation (AUPR) ----------
            model.eval()
            all_logits, all_labels = [], []
            with torch.no_grad():
                for lig_fp, prot_graph, labels, mask_prot in val_loader:
                    lig_fp, prot_graph, labels, mask_prot =  lig_fp.to(device), prot_graph.to(device), labels.to(device), mask_prot.to(device)
                    logits = model(lig_fp, prot_graph, mask_prot).squeeze(-1)
                    all_logits.append(logits[mask_prot].cpu())
                    all_labels.append(labels[mask_prot].cpu())
            all_logits = torch.cat(all_logits).numpy()
            all_labels = torch.cat(all_labels).numpy()
            val_aupr = average_precision_score(all_labels, all_logits)
            print(f"Epoch {epoch:03d} | train loss {train_loss:.4f} | val AUPR {val_aupr:.4f}")
            if val_aupr > best_aupr:
                best_aupr, wait = val_aupr, 0
                torch.save(model.state_dict(), f"{save_dir}/model_fold{fold}.pt")
                with open(f"{save_dir}/val_fold{fold}.txt", "w") as f:
                    for y, s in zip(all_labels, all_logits):
                        f.write(f"{y:.4f}\t{s:.4f}\n")
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping")
                    break

def train_MMAlloMut(pdb_db='af3', distance_cutoff=8, plm_model_name='esm2t6', task_name='AM'):
    save_name = f'{pdb_db}_{plm_model_name}_{distance_cutoff}'
    save_dir = f"pretrained/{task_name}/{save_name}_a_no_selfattention"
    os.makedirs(save_dir, exist_ok=True)
    if plm_model_name == 'esm2t6': plm_dim =320
    elif plm_model_name == 'ankh': plm_dim =1536
    elif plm_model_name == 'onehot': plm_dim =20
    batch_size, hidden_dim = 40, 256
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(f'dataset/{task_name}/{task_name}_processed.csv', sep='\t')
    groups = df['uniprot_id'].values
    full_dataset = MutProtSiteDataset(protein_graph_dir=f'dataset/{task_name}/protein/{save_name}_graph')
    gkf = GroupKFold(n_splits=5)
    for fold,(train_idx,val_idx) in enumerate(gkf.split(df, groups=groups)):
        model = MMAlloMutate(in_dim_dict={'prot_plm':plm_dim*2, 'prot_edge':15}, hidden_dim=hidden_dim).to(device)
        train_dataset = Subset(full_dataset, train_idx)
        val_dataset = Subset(full_dataset, val_idx)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn_mut)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn_mut)     
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = nn.BCEWithLogitsLoss()
        best_acc, wait, patience = 0., 0, 8
        for epoch in range(1, 101):
            # ---------- train ----------
            model.train(); train_loss = 0.
            for prot_graphs, sites, labels, mask_prot in train_loader:
                prot_graphs, sites, labels, mask_prot =  prot_graphs.to(device), sites.to(device), labels.to(device), mask_prot.to(device)
                logits = model(prot_graphs, sites, mask_prot).squeeze(-1)
                loss = criterion(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            # ---------- validation (AUPR) ----------
            model.eval()
            all_logits, all_labels = [], []
            with torch.no_grad():
                for prot_graphs, sites, labels, mask_prot in val_loader:
                    prot_graphs, sites, labels, mask_prot =  prot_graphs.to(device), sites.to(device), labels.to(device), mask_prot.to(device)
                    logits = model(prot_graphs, sites, mask_prot).squeeze(-1)
                    all_logits.append(logits.cpu())
                    all_labels.append(labels.cpu())
            all_logits = torch.cat(all_logits).numpy()
            all_labels = torch.cat(all_labels).numpy()
            preds = (all_logits > 0).astype(int)
            val_acc = accuracy_score(all_labels, preds)
            print(f"Epoch {epoch:03d} | train loss {train_loss:.4f} | val ACC {val_acc:.4f}")
            if val_acc > best_acc:
                best_acc, wait = val_acc, 0
                torch.save(model.state_dict(), f"{save_dir}/model_fold{fold}.pt")
                with open(f"{save_dir}/val_fold{fold}.txt", "w") as f:
                    for y, s in zip(all_labels, all_logits):
                        f.write(f"{y:.4f}\t{s:.4f}\n")
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping")
                    break


# train_MMAlloBind(distance_cutoff=10, plm_model_name='esm2t6')
# train_MMAlloBind(distance_cutoff=10, plm_model_name='ankh')
# train_MMAlloBind(distance_cutoff=10, plm_model_name='onehot')


# train_MMAlloMut(distance_cutoff=10, plm_model_name='ankh')
# train_MMAlloMut(distance_cutoff=10, plm_model_name='esm2t6')
# train_MMAlloMut(distance_cutoff=10, plm_model_name='onehot')




