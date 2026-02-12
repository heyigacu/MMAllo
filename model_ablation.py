from model import *

class MMAlloBind_no_graph(nn.Module):
    def __init__(self, in_dim_dict={'prot_plm':320, 'lig_fp':1024, 'prot_edge':15}, 
                 max_protein_length=1500, dropout=0.1, hidden_dim=512):
        super().__init__()
        self.lig_mlp = MLP(in_dim_dict['lig_fp'], hidden_dim, hidden_dim)
        self.prot_node_mlp = MLP(in_dim_dict['prot_plm'], hidden_dim, hidden_dim)
        self.cross_encoder=TransformerBlock(d_model=hidden_dim,num_heads=4,dropout=dropout)
        self.prot_sequence_encoder=TransformerBlock(d_model=hidden_dim,num_heads=4,dropout=dropout)
        self.pocket_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.max_protein_length = max_protein_length
        self.return_feature = True

    def forward(self, lig_fp, prot_graph, mask_prot):
        lig_feat = self.lig_mlp(lig_fp).unsqueeze(1)
        prot_g_node = self.prot_node_mlp(prot_graph.ndata['plm'])       
        prot_node = pad_from_mask(prot_g_node, mask_prot) 
        prot_node = self.cross_encoder(q=prot_node,k=lig_feat,v=lig_feat,k_mask=None)*mask_prot.unsqueeze(-1).float()
        prot_node = self.prot_sequence_encoder(q=prot_node,k=prot_node,v=prot_node,k_mask=mask_prot)*mask_prot.unsqueeze(-1).float()
        pocket_logits = self.pocket_predictor(prot_node)
        return pocket_logits.squeeze(-1)


class MMAlloMutate_no_graph(nn.Module):
    def __init__(self, in_dim_dict={'prot_plm':320, 'prot_edge':15}, 
                 max_protein_length=1500, dropout=0.1, hidden_dim=512):
        super().__init__()
        self.prot_node_mlp = MLP(in_dim_dict['prot_plm'], hidden_dim, hidden_dim)
        self.prot_edge_mlp = MLP(in_dim_dict['prot_edge'], hidden_dim, hidden_dim)
        self.prot_sequence_encoder=TransformerBlock(d_model=hidden_dim,num_heads=4,dropout=dropout)
        self.site_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.max_protein_length = max_protein_length
        self.return_feature = True

    def forward(self, prot_graph, site, mask_prot):
        prot_g_node = self.prot_node_mlp(prot_graph.ndata['plm'])        
        prot_node = pad_from_mask(prot_g_node, mask_prot) 
        prot_node = self.prot_sequence_encoder(q=prot_node,k=prot_node,v=prot_node,k_mask=mask_prot)*mask_prot.unsqueeze(-1).float()
        idx = site.unsqueeze(-1).expand(-1, -1, prot_node.size(-1))  # [B,1,256]
        site_feat = torch.gather(prot_node, 1, idx).squeeze(1) 

        site_logits = self.site_predictor(site_feat)
        return site_logits.squeeze(-1)
