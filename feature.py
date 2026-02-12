import numpy as np
import pandas as pd
import shutil
import torch, dgl
import esm
import os
import numpy as np
from Bio.PDB import PDBParser, is_aa
from rdkit import Chem
import rdkit.Chem.AllChem as AllChem
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

"""
ligand
"""



def MorganFingerPrint_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024))


def generate_all_morgans(df_path, name_column='UniprotID', smiles_column='modulator_smiles', save_dir='dataset/public/dgl'):
    os.makedirs(save_dir, exist_ok=True)
    df=pd.read_csv(df_path,sep='\t')
    pairs = list(set(zip(df[name_column], df[smiles_column])))
    for name, smiles in pairs:
        if os.path.exists(f'{save_dir}/{name}.npy'): continue
        np.save(f'{save_dir}/{name}.npy', MorganFingerPrint_smiles(smiles))


def load_all_morgans(df_path, name_column='modulator_alias', save_dir='dataset/public/dgl'):
    df=pd.read_csv(df_path,sep='\t')
    names=df[name_column].unique().tolist()
    morgans={}
    for name in names:
        path=f"{save_dir}/{name}.npy"
        if not os.path.exists(path): continue
        morgans[name]=np.load(path)
    return morgans

"""
protein
"""
ESM_MODELS_INFO = {
    "esm2_t6_8M_UR50D": {"layers": 6, "hidden_size": 320},
    "esm2_t12_35M_UR50D": {"layers": 12, "hidden_size": 480},
    "esm2_t30_150M_UR50D": {"layers": 30, "hidden_size": 640},
    "esm2_t33_650M_UR50D": {"layers": 33, "hidden_size": 1280},
    "esm2_t36_3B_UR50D": {"layers": 36, "hidden_size": 2560},
    "esm2_t48_15B_UR50D": {"layers": 48, "hidden_size": 5120}, 
    "esm1v_t33_650M_UR90S_1": {"layers": 33, "hidden_size": 1280}, 
}


def esm_embeddings(tuple_list, esm_model_name='esm2_t6_8M_UR50D', save_dir='single_mut/WT'):
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(f'tools/esm/{esm_model_name}.pt')
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    batch_labels, batch_strs, batch_tokens = batch_converter(tuple_list)
    batch_lens = (batch_tokens != alphabet.padding_idx).sum(1) 
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[model.num_layers], return_contacts=False)
        token_representations = results["representations"][model.num_layers]
    for i, tokens_len in enumerate(batch_lens):
        aa_emb = token_representations[i, 1:tokens_len-1].cpu().numpy()
        np.save(f'{save_dir}/{batch_labels[i]}.npy', aa_emb)

def generate_all_esm(tuple_ls, esm_model_name='esm2_t6_8M_UR50D', batch_size=50, save_dir='public/WT', temp_output_dir='esm_output'):
    os.makedirs(temp_output_dir, exist_ok=True)
    tasks = list(range(0, len(tuple_ls), batch_size))
    for i in range(len(tasks)):
        print(f'Processing task {i+1}/{len(tasks)}')
        if i != (len(tasks) - 1):
            esm_embeddings(tuple_ls[tasks[i]:tasks[i+1]], esm_model_name, save_dir)
        else:
            esm_embeddings(tuple_ls[tasks[i]:], esm_model_name, save_dir)
    shutil.rmtree(temp_output_dir)


AA = "ACDEFGHIKLMNPQRSTVWY"
AA2IDX = {a:i for i,a in enumerate(AA)}

def seq_to_onehot(seq):
    L = len(seq)
    onehot = np.zeros((L, 20), dtype=np.float32)
    for i,a in enumerate(seq):
        if a in AA2IDX:
            onehot[i, AA2IDX[a]] = 1.0
    return onehot

def generate_all_onehot(tuple_ls, save_dir='public/WT'):
    os.makedirs(save_dir, exist_ok=True)
    for name, seq in tuple_ls:
        np.save(os.path.join(save_dir, f"{name}.npy"), seq_to_onehot(seq))

def generate_all_ankh(tuple_ls, ankh_model_name='ankh-large', device='cuda', save_dir=''):     
    ankh_path=f'tools/ankh/{ankh_model_name}'
    tokenizer = AutoTokenizer.from_pretrained(ankh_path)
    model = T5EncoderModel.from_pretrained(ankh_path)
    model.to(device)
    model.eval()
    for uniprot_id,sequence in tuple_ls:
        if os.path.exists(f'{save_dir}/{uniprot_id}.npy'):
            continue
        ids = tokenizer.batch_encode_plus([list(sequence)], add_special_tokens=True, padding=True, is_split_into_words=True, return_tensors="pt")
        input_ids = ids['input_ids'].to(device)
        attention_mask = ids['attention_mask'].to(device)
        with torch.no_grad():
            embedding_repr = model(input_ids=input_ids,attention_mask=attention_mask)
            emb = embedding_repr.last_hidden_state[0,:len(sequence)].cpu().numpy()
            np.save(f'{save_dir}/{uniprot_id}.npy',emb)


def generate_all_plm_embeddings(df_path, name_column, sequence_column, plm_model_name, save_dir):
    df = pd.read_csv(df_path, sep="\t")
    os.makedirs(save_dir, exist_ok=True)
    tuple_ls = list(set(zip(df[name_column], df[sequence_column])))
    need_tuple_ls = []
    for name,seq in tuple_ls:
        if not os.path.exists(f'{save_dir}/{name}.npy'):
            need_tuple_ls.append((name, seq))
    print(len(need_tuple_ls))
    print(plm_model_name)
    if plm_model_name == 'ankh':
        ankh_model_name='ankh-large'
        generate_all_ankh(tuple_ls=need_tuple_ls, ankh_model_name=ankh_model_name, device='cuda', save_dir=save_dir)
    elif plm_model_name == 'esm2t6':
        esm_model_name='esm2_t6_8M_UR50D'
        generate_all_esm(tuple_ls=need_tuple_ls, esm_model_name=esm_model_name, batch_size=50, save_dir=save_dir)
    elif plm_model_name == 'esm1v':
        esm_model_name='esm1v_t33_650M_UR90S_1'
        generate_all_esm(tuple_ls=need_tuple_ls, esm_model_name=esm_model_name, batch_size=10, save_dir=save_dir)    
    elif plm_model_name == 'onehot':
        generate_all_onehot(tuple_ls=need_tuple_ls, save_dir=save_dir)    
                            


def _norm(x,e=1e-8): return x/(np.linalg.norm(x,axis=-1,keepdims=True)+e)

def _frames_from_ca(ca):
    N=ca.shape[0]; O=np.zeros((N,3,3),np.float32)
    z=np.zeros((N,3),np.float32); z[1:-1]=_norm(ca[2:]-ca[:-2])
    ref=np.tile(np.array([0.,0.,1.],np.float32),(N,1))
    bad=np.abs((z*ref).sum(-1))>0.95; ref[bad]=np.array([0.,1.,0.],np.float32)
    x=_norm(np.cross(ref,z)); y=np.cross(z,x)
    O[:,:,0]=x; O[:,:,1]=y; O[:,:,2]=z
    return O

def _quat_from_R(R):
    tr=R[:,0,0]+R[:,1,1]+R[:,2,2]
    w=np.sqrt(np.maximum(0.,1.+tr))/2.
    q=np.zeros((R.shape[0],4),np.float32); q[:,3]=w
    d=4.*np.maximum(w,1e-8)
    q[:,0]=(R[:,2,1]-R[:,1,2])/d
    q[:,1]=(R[:,0,2]-R[:,2,0])/d
    q[:,2]=(R[:,1,0]-R[:,0,1])/d
    return _norm(q)


def build_ca_dgl_graph(ca, esm, mask=None, cutoff=10., rbf_num=8, D_max=20.):
    N=ca.shape[0]
    if mask is None: mask=np.ones(N,bool)
    O=_frames_from_ca(ca)
    d=ca[:,None,:]-ca[None,:,:]; D=np.linalg.norm(d,axis=-1)
    vs=np.zeros(N,bool); vs[1:-1]=True
    m=(D<=cutoff)&(D>0)&(mask[:,None]&mask[None,:])&vs[:,None]
    s,t=np.where(m)
    dv=ca[t]-ca[s]; dist=np.linalg.norm(dv,axis=-1)
    du=_norm(np.einsum('eij,ej->ei',O[s].transpose(0,2,1),dv))
    R=np.einsum('eij,ejk->eik',O[s].transpose(0,2,1),O[t])
    q=_quat_from_R(R)
    mu=np.linspace(0.,D_max,rbf_num); rbf=np.exp(-((dist[:,None]-mu)/(D_max/rbf_num))**2)
    g=dgl.graph((s,t),num_nodes=N)
    g.ndata['plm']=torch.from_numpy(esm.astype(np.float32))
    g.edata['local']=torch.from_numpy(np.concatenate([du,q,rbf],-1).astype(np.float32))
    return g

def pdb2ca(pdb_file, chain_id=None):
    parser=PDBParser(QUIET=True)
    model=parser.get_structure('p',pdb_file)[0]
    chain=model[chain_id] if chain_id else next(model.get_chains())
    ca=[res['CA'].get_coord() for res in chain
        if is_aa(res, standard=True) and 'CA' in res]
    return np.array(ca, dtype=np.float32)


def generate_all_dgl_graphs(df_path, name_column='UniprotID', sequence_column='Sequence', cutoff=10., plm_model_name='esm2t6',
                            pdb_dir='dataset/public/pdb', plm_dir='dataset/public/esm', save_dir='dataset/public/dgl'):
    generate_all_plm_embeddings(df_path, name_column, sequence_column, plm_model_name, plm_dir)
    os.makedirs(save_dir, exist_ok=True)
    df=pd.read_csv(df_path,sep='\t')
    names=df[name_column].unique().tolist()
    for name in names:
        if os.path.exists(f"{save_dir}/{name}.bin"):
            continue
        pdb_path=f"{pdb_dir}/{name}.pdb"
        ca=pdb2ca(pdb_path)
        # cmd = f"fpocket -f {pdb_path}"
        # os.system(cmd)    
        plm=np.load(f"{plm_dir}/{name}.npy")
        g=build_ca_dgl_graph(ca, plm, cutoff=cutoff)
        dgl.save_graphs(f"{save_dir}/{name}.bin", [g])

def generate_all_mut_graphs(df_path, cutoff=10., plm_model_name='esm2t6',
                            pdb_dir='dataset/public/pdb', plm_dir='dataset/public/esm', save_dir='dataset/public/dgl'):
    generate_all_plm_embeddings(df_path, name_column='uniprot_id', sequence_column='wt_sequence', plm_model_name=plm_model_name, save_dir=plm_dir)
    generate_all_plm_embeddings(df_path, name_column='mut_name', sequence_column='mut_sequence', plm_model_name=plm_model_name, save_dir=plm_dir)
    os.makedirs(save_dir, exist_ok=True)
    df=pd.read_csv(df_path,sep='\t')
    print(1)
    for index,row in df.iterrows():
        if os.path.exists(f"{save_dir}/{row['mut_name']}.bin"):
            continue
        ca=pdb2ca(f"{pdb_dir}/{row['uniprot_id']}.pdb")
        # plm=np.load(f"{plm_dir}/{row['mut_name']}.npy")-np.load(f"{plm_dir}/{row['uniprot_id']}.npy")
        plm = np.concatenate([
            np.load(f"{plm_dir}/{row['mut_name']}.npy"),
            np.load(f"{plm_dir}/{row['uniprot_id']}.npy")
        ], axis=-1)
        g=build_ca_dgl_graph(ca, plm, cutoff=cutoff)
        dgl.save_graphs(f"{save_dir}/{row['mut_name']}.bin", [g])



def load_all_dgl_graphs(df_path, name_column='UniprotID', save_dir='dataset/public/dgl'):
    df=pd.read_csv(df_path,sep='\t')
    names=df[name_column].unique().tolist()
    graphs = {}
    for name in names:
        graphs[name] = dgl.load_graphs(f"{save_dir}/{name}.bin")[0][0]
    return graphs

def process_allobind(task_name, cutoff=8, plm_model_name='ankh', pdb_db='af3', base_dir='dataset'):
    df_path = f"{base_dir}/{task_name}/{task_name}_processed.csv"
    task_dir = f"{base_dir}/{task_name}"
    pdb_dir=f"{task_dir}/protein/{pdb_db}"
    plm_dir=f"{task_dir}/protein/{plm_model_name}"
    save_dir=f"{task_dir}/protein/{pdb_db}_{plm_model_name}_{str(cutoff)}_graph"
    generate_all_dgl_graphs(df_path, name_column='pdb_uniprot', sequence_column='sequence', cutoff=cutoff,  plm_model_name=plm_model_name, 
                            pdb_dir=pdb_dir, plm_dir=plm_dir, save_dir=save_dir)
                            
    generate_all_morgans(df_path, name_column='modulator_alias', smiles_column='modulator_smiles', save_dir=f"{task_dir}/ligand/morgan")


def process_allobind_predict(task_name, cutoff=8, plm_model_name='ankh', pdb_db='af3', base_dir='dataset'):
    df_path = f"{base_dir}/{task_name}/{task_name}_processed.csv"
    task_dir = f"{base_dir}/{task_name}"
    pdb_dir=f"{task_dir}/protein/{pdb_db}"
    plm_dir=f"{task_dir}/protein/{plm_model_name}"
    save_dir=f"{task_dir}/protein/{pdb_db}_{plm_model_name}_{str(cutoff)}_graph"
    generate_all_dgl_graphs(df_path, name_column='protein_name', sequence_column='protein_sequence', cutoff=cutoff,  plm_model_name=plm_model_name, 
                            pdb_dir=pdb_dir, plm_dir=plm_dir, save_dir=save_dir)
                            
    generate_all_morgans(df_path, name_column='modulator_name', smiles_column='modulator_smiles', save_dir=f"{task_dir}/ligand/morgan")



def process_allomut(task_name, cutoff=8, plm_model_name='esm2t6', pdb_db='af3', base_dir='dataset'):
    df_path = f"{base_dir}/{task_name}/{task_name}_processed.csv"
    task_dir = f"{base_dir}/{task_name}"
    pdb_dir=f"{task_dir}/protein/{pdb_db}"
    plm_dir=f"{task_dir}/protein/{plm_model_name}"
    save_dir=f"{task_dir}/protein/{pdb_db}_{plm_model_name}_{str(cutoff)}_graph"
    generate_all_mut_graphs(df_path, cutoff=cutoff, plm_model_name=plm_model_name,pdb_dir=pdb_dir, plm_dir=plm_dir, save_dir=save_dir)
                   

if __name__ == '__main__':

 
    # for cutoff in range(4, 13):
    #     process_allobind('AlloBench', cutoff=cutoff, plm_model_name='ankh', pdb_db='af3')
    cutoff = 10
    # process_allobind('AlloBench', cutoff=cutoff, plm_model_name='onehot', pdb_db='af3')
    # process_allobind('AlloBench', cutoff=cutoff, plm_model_name='ankh', pdb_db='af3')
    # process_allobind('AlloBench', cutoff=cutoff, plm_model_name='esm2t6', pdb_db='af3')
    # process_allomut('AM', cutoff=cutoff, plm_model_name='ankh', pdb_db='af3')
    # process_allomut('AM', cutoff=cutoff, plm_model_name='esm2t6', pdb_db='af3')
    process_allomut('AM', cutoff=cutoff, plm_model_name='onehot', pdb_db='af3')
    # process_allomut('AM', cutoff=cutoff, plm_model_name='esm1v', pdb_db='af3')

    
