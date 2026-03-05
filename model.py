import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.weight_norm import weight_norm

class DRPMC(nn.Module):
    def __init__(self, cell_exp_dim, cell_mut_dim, cell_meth_dim, cell_path_dim, **config):
        super(DRPMC, self).__init__()
        drug_out_dim = config['drug']['drug_out_dim']
        cell_out_dim = config['cell']['cell_out_dim']
        ban_heads = config['ban']['ban_heads']
        mlp_in_dim = config['mlp']['mlp_in_dim']
        mlp_hidden_dim = config['mlp']['mlp_hidden_dim']
        self.drug_embedding = MGDrug(drug_out_dim, use_morgan=True, use_espf=True, use_pubchem=True)

        self.cell_embedding = MultiScaleFlowGatedCell(
            exp_in_dim=cell_exp_dim,
            mut_in_dim=cell_mut_dim,
            meth_in_dim=cell_meth_dim,
            path_in_dim=cell_path_dim,
            out_dim=config['cell']['cell_out_dim'],
            scales=config['cell'].get('scales', [128, 256]),
            dropout_p=config['cell'].get('dropout', 0.1)
        )
        self.ban = DFCM(v_dim=drug_out_dim, q_dim=cell_out_dim, output_dim=ban_heads,
                     dropout=config['ban']['dropout_rate'])
        self.mlp = MLP(mlp_in_dim, mlp_hidden_dim, out_dim=1)

    def forward(self, drug_data, cell_data):
        v_d = self.drug_embedding(drug_data)
        v_c = self.cell_embedding(cell_data[0], cell_data[1], cell_data[2], cell_data[3])
        f = self.ban(v_d, v_c)
        att=None
        predict = self.mlp(f)
        predict = torch.squeeze(predict)
        return predict, att

class MGDrug(nn.Module):
    def __init__(self, out_dim, use_morgan=False, use_espf=False, use_pubchem=True):
        super(MGDrug, self).__init__()
        self.use_morgan = use_morgan
        self.use_espf = use_espf
        self.use_pubchem = use_pubchem

        self.rnn = nn.GRU(input_size=out_dim, hidden_size=out_dim, batch_first=True)

        #morgan finger print
        self.morgan_fp = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, out_dim)
        )

        #espf finger print
        self.espf_fp = nn.Sequential(
            nn.Linear(2586, 1024),
            nn.ReLU(),
            nn.Linear(1024, out_dim)
        )

        # # pubchem finger print
        self.pubchem_fp = nn.Sequential(
            nn.Linear(881, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim)
        )

    def forward(self, finger_print):
        x_drug = []

        if self.use_morgan:
            morgan_f = self.morgan_fp(finger_print[0]).unsqueeze(1)  # Adding sequence dimension
            x_drug.append(morgan_f)

        if self.use_espf:
            espf_f = self.espf_fp(finger_print[1]).unsqueeze(1)  # Adding sequence dimension
            x_drug.append(espf_f)

        if self.use_pubchem:
            pubchem_f = self.pubchem_fp(finger_print[2]).unsqueeze(1)  # Adding sequence dimension
            x_drug.append(pubchem_f)

        # Stack the embeddings for all fingerprints
        out = torch.cat(x_drug, dim=1)  # Concatenate along the sequence dimension

        # Pass the concatenated sequence through the RNN
        rnn_out, _ = self.rnn(out)  # RNN output
        return rnn_out


class MultiScaleFlowGatedCell(nn.Module):
    def __init__(self, exp_in_dim, mut_in_dim, meth_in_dim, path_in_dim,
                 out_dim, scales=[128, 256], dropout_p=0.1):
        super().__init__()
        self.scales = scales
        dims = {'exp': exp_in_dim, 'mut': mut_in_dim,
                'meth': meth_in_dim, 'path': path_in_dim}
        self.branches = nn.ModuleDict()
        self.res_projs = nn.ModuleDict({mod: nn.Linear(dim, out_dim)
                                         for mod, dim in dims.items()})

        for mod, dim in dims.items():
            for scale in scales:
                self.branches[f'{mod}_branch_{scale}'] = nn.Sequential(
                    nn.Linear(dim, scale),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(scale, out_dim)
                )

            self.branches[f'{mod}_gate'] = nn.Linear(dim, len(scales))

    def forward(self, exp, mut, meth, path):
        inputs = {'exp': exp, 'mut': mut, 'meth': meth, 'path': path}
        feats = []
        for mod in ['exp', 'mut', 'meth', 'path']:
            x = inputs[mod]  # [B, dim]
            scale_feats = []
            for scale in self.scales:
                out = self.branches[f'{mod}_branch_{scale}'](x)
                out = out + self.res_projs[mod](x)  # 等权残差
                scale_feats.append(out.unsqueeze(2))
            # [B, out_dim, S]
            scale_feats = torch.cat(scale_feats, dim=2)

            gates = self.branches[f'{mod}_gate'](x)
            gates = torch.softmax(gates, dim=1).unsqueeze(1)  # [B,1,S]
            mod_feat = (scale_feats * gates).sum(dim=2)  # [B, out_dim]
            feats.append(mod_feat.unsqueeze(1))

        # [B,4,out_dim]
        return torch.cat(feats, dim=1)

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(hidden_dim)):
            if i == len(hidden_dim) - 1:
                break
            layers.append(nn.Linear(hidden_dim[i], hidden_dim[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim[i + 1]))
        self.fc1 = nn.Linear(in_dim, hidden_dim[0])
        self.bn1 = nn.BatchNorm1d(hidden_dim[0])
        self.hidden = nn.Sequential(*layers)
        self.fc2 = nn.Linear(hidden_dim[-1], out_dim)

    def forward(self, x):
        x = self.bn1(F.relu(self.fc1(x)))
        x = self.hidden(x)
        x = self.fc2(x)
        return x

class DFCM(nn.Module):
    def __init__(self, v_dim, q_dim, output_dim, dropout=0.5, attention_type='mean'):
        super(DFCM, self).__init__()
        self.output_dim = output_dim
        self.attention_type = attention_type

        # Projection layers
        self.v_proj = nn.Linear(v_dim, output_dim)
        self.q_proj = nn.Linear(q_dim, output_dim)

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.zeros_(self.q_proj.bias)

    def forward(self, v, q):
        """
        Args:
            v: [batch_size, seq_len_v, v_dim]
            q: [batch_size, seq_len_q, q_dim]
        """
        batch_size = v.size(0)

        # Project to common space
        v_proj = self.v_proj(v)  # [batch, seq_len_v, output_dim]
        q_proj = self.q_proj(q)  # [batch, seq_len_q, output_dim]

        # Handle sequence length mismatch
        if v_proj.size(1) != q_proj.size(1):
            if self.attention_type == 'mean':
                if v_proj.size(1) > q_proj.size(1):
                    v_proj = v_proj.mean(dim=1, keepdim=True)
                    v_proj = v_proj.expand(-1, q_proj.size(1), -1)
                else:
                    q_proj = q_proj.mean(dim=1, keepdim=True)
                    q_proj = q_proj.expand(-1, v_proj.size(1), -1)

        # Element-wise multiplication
        fused_vector = v_proj * q_proj

        # Global average pooling over sequence dimension
        fused_vector = fused_vector.mean(dim=1)  # [batch, output_dim]

        return self.dropout(fused_vector)