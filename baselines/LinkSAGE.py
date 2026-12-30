# -*- coding: utf-8 -*-
"""
=====================================================================
论文: LinkSAGE: Optimizing Job Matching Using Graph Neural Networks
      (Liu et al., LinkedIn, KDD'24)
"""
import os
import re
import math
import time
import random
import argparse
import multiprocessing as mp
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, f1_score
import warnings
warnings.filterwarnings('ignore')

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(BASE_DIR)
DATASET_PATH = os.path.join(CODE_DIR, "dataset", "raw_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "LinkSAGE_models")

dense_feas = ['岗位薪资下限(K)', '岗位薪资上限(K)', 'work_length', '总分', '岗位招聘人数']
sparse_feas_user = ['UserID', '性别', '专业']
sparse_feas_job = ['JobID', '企业融资阶段', '企业人员规模', '企业休息时间', '企业加班情况',
                   '岗位一级类别', '岗位三级类别', '岗位工作经验', '岗位招聘类型']
sparse_feas_match = ['match_degree', 'match_loc_job', 'match_loc_corp']
sparse_feas = sparse_feas_user + sparse_feas_job + sparse_feas_match
vec_feas = ['skill_job_%d' % i for i in range(1, 9)] + ['skill_user_%d' % i for i in range(1, 9)]
SKILL_DIM = 8
FEAT_DIM = len(dense_feas) + len(sparse_feas) + len(vec_feas)   # 5 + 15 + 16 = 36

def _patch_numpy_randomstate_ctor():
    try:
        import inspect
        import numpy.random._pickle as np_pickle
        ctor = getattr(np_pickle, "__randomstate_ctor", None)
        if ctor is None:
            return
        try:
            sig = inspect.signature(ctor)
            params = sig.parameters.values()
            has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
            positional = [p for p in params
                          if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
            if has_varargs or len(positional) >= 2:
                return
        except (ValueError, TypeError):
            pass
        np_pickle.__randomstate_ctor = lambda *a, **k: np.random.RandomState()
        print("  [compat] 已修补 numpy.random._pickle.__randomstate_ctor")
    except Exception as e:
        print("  [compat] 跳过修补:", e)


def _skills_to_vector(skills):
    if pd.isna(skills):
        return []
    return [s.strip() for s in str(skills).split(',') if s.strip()]


def load_and_encode_data(max_samples=0, w2v_path=None):
    df = pd.read_csv(DATASET_PATH, dtype={'UserID': 'str', 'JobID': 'str', 'label': 'str'})
    if max_samples and max_samples > 0:
        df = df.head(max_samples).copy()
    df = df.reset_index(drop=True)

    df['skill_job'] = df['skill_entity_en_job'].apply(_skills_to_vector)
    df['skill_user'] = df['skill_entity_en_user'].apply(_skills_to_vector)
    if w2v_path is None:
        w2v_path = os.path.join(CODE_DIR, "dataset", "word2vec_all.model")
    from gensim.models import Word2Vec
    _patch_numpy_randomstate_ctor()
    try:
        w2v = Word2Vec.load(w2v_path)
    except TypeError:
        w2v = Word2Vec.load(w2v_path)
    present = set(w2v.wv.index_to_key)

    def to_vec(skills):
        vecs = [np.asarray(w2v.wv[s], dtype=np.float32).reshape(-1)
                for s in skills if s in present]
        if vecs:
            return np.mean(vecs, axis=0)
        return np.zeros(8, dtype=np.float32)

    job_vecs = df['skill_job'].apply(to_vec)
    user_vecs = df['skill_user'].apply(to_vec)
    for i in range(8):
        df['skill_job_%d' % (i + 1)] = job_vecs.apply(lambda v: float(v[i]) if len(v) > i else 0.0)
        df['skill_user_%d' % (i + 1)] = user_vecs.apply(lambda v: float(v[i]) if len(v) > i else 0.0)

    encoders = {}
    sparse_vals = []
    for f in sparse_feas:
        le = LabelEncoder()
        df[f] = le.fit_transform(df[f].astype(str))
        encoders[f] = le
        sparse_vals.append(df[f].values.astype(np.float32))
    sparse_mat = np.stack(sparse_vals, axis=1)

    mms = MinMaxScaler()
    dense_mat = mms.fit_transform(df[dense_feas].values.astype(np.float32))

    vec_mat = df[vec_feas].values.astype(np.float32)
    feat = np.concatenate([dense_mat, sparse_mat, vec_mat], axis=1).astype(np.float32)

    user_ids = df['UserID'].values.astype(np.int64)
    job_ids = df['JobID'].values.astype(np.int64)
    labels = df['label'].astype(int).values
    return df, feat, user_ids, job_ids, labels, encoders


def train_test_val_split_idx(idx, ratio_train=0.6, ratio_test=0.2, ratio_val=0.2):
    tr, mid = train_test_split(idx, test_size=1 - ratio_train, random_state=20)
    ratio = ratio_val / (ratio_test + ratio_val)
    te, va = train_test_split(mid, test_size=ratio, random_state=20)
    return tr, te, va


class HeteroGraph:

    NODE_TYPES = ['member', 'job', 'skill', 'title', 'company', 'position']

    def __init__(self):
        self.node_type = []          # 每个节点的类型字符串
        self.type_ids = {}           # 类型 -> 整数 id
        self.name2id = {}            # (type, name) -> 节点 id
        self.edges = []              # (src, dst) 无向边（两侧都存）
        self.node_feat = []          # 节点初始特征（list of np.array）

    def add_node(self, ntype, name, feat=None):
        key = (ntype, str(name))
        if key not in self.name2id:
            nid = len(self.node_type)
            self.name2id[key] = nid
            self.node_type.append(ntype)
            self.node_feat.append(None if feat is None else np.asarray(feat, dtype=np.float32))
        return self.name2id[key]

    def add_edge(self, a, b, reciprocal=True):
        self.edges.append((a, b))
        if reciprocal:
            self.edges.append((b, a))

    def build(self, feat_dim=FEAT_DIM):
        n = len(self.node_type)
        for t in self.NODE_TYPES:
            self.type_ids[t] = self.NODE_TYPES.index(t)

        adj_sum = [np.zeros(feat_dim, dtype=np.float32) for _ in range(n)]
        adj_cnt = [0 for _ in range(n)]
        for a, b in self.edges:
            if self.node_feat[a] is not None:
                adj_sum[b] += self.node_feat[a]; adj_cnt[b] += 1
            if self.node_feat[b] is not None:
                adj_sum[a] += self.node_feat[b]; adj_cnt[a] += 1
        for i in range(n):
            if self.node_feat[i] is None:
                if adj_cnt[i] > 0:
                    self.node_feat[i] = adj_sum[i] / adj_cnt[i]
                else:
                    self.node_feat[i] = np.zeros(feat_dim, dtype=np.float32)

        x = torch.tensor(np.stack(self.node_feat), dtype=torch.float32)      # (n, 36)
        typ = torch.tensor([self.type_ids[t] for t in self.node_type], dtype=torch.long)
        if self.edges:
            ei = torch.tensor(self.edges, dtype=torch.long).t().contiguous()  # (2, E)
        else:
            ei = torch.empty((2, 0), dtype=torch.long)
        return x, typ, ei

    def stats(self):
        from collections import Counter
        c = Counter(self.node_type)
        return dict(c), len(self.edges)


def build_hetero_graph(df, feat, user_ids, job_ids, labels, train_idx):
    g = HeteroGraph()
    u_node = {}
    j_node = {}
    for k in range(len(df)):
        u = int(user_ids[k]); j = int(job_ids[k])
        if u not in u_node:
            u_node[u] = g.add_node('member', 'u%d' % u, feat[k])
        if j not in j_node:
            j_node[j] = g.add_node('job', 'j%d' % j, feat[k])

    for k in train_idx:
        row = df.iloc[k]
        u = u_node[int(user_ids[k])]
        j = j_node[int(job_ids[k])]
        # skill 边
        for s in row['skill_user']:
            g.add_edge(u, g.add_node('skill', 's:' + s))
        for s in row['skill_job']:
            g.add_edge(j, g.add_node('skill', 's:' + s))
        # title 边（专业 / 岗位名称）
        g.add_edge(u, g.add_node('title', 't:' + str(row['专业'])))
        g.add_edge(j, g.add_node('title', 't:' + str(row['岗位名称'])))
        # company 边（企业属性串）
        comp = '|'.join(str(row[c]) for c in ['企业融资阶段', '企业人员规模', '企业休息时间', '企业加班情况'])
        g.add_edge(j, g.add_node('company', 'c:' + comp))
        # position 边（岗位类别串）
        pos = '|'.join(str(row[c]) for c in ['岗位一级类别', '岗位三级类别', '岗位工作经验', '岗位招聘类型'])
        g.add_edge(j, g.add_node('position', 'p:' + pos))

    n_inter = 0
    for k in train_idx:
        if int(labels[k]) == 1:
            g.add_edge(u_node[int(user_ids[k])], j_node[int(job_ids[k])], reciprocal=True)
            n_inter += 1

    x, typ, ei = g.build()
    return g, x, typ, ei, u_node, j_node, n_inter


class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=2, aggregator='mean', dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.aggregator = aggregator
        self.in_dims = [in_dim if i == 0 else hidden_dim for i in range(num_layers)]
        self.f = nn.ModuleList([nn.Linear(d, hidden_dim) for d in self.in_dims])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        if aggregator == 'attention':
            self.att = nn.ModuleList([nn.Linear(hidden_dim * 2, 1) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def _aggregate(self, h, edge_index, layer):
        src, dst = edge_index[0], edge_index[1]
        n, d = h.size(0), h.size(1)
        E = edge_index.size(1)
        dst_2d = dst.unsqueeze(-1).expand(E, d)
        if self.aggregator == 'attention':
            h_src, h_dst = h[src], h[dst]
            score = self.att[layer](torch.cat([h_dst, h_src], dim=-1)).squeeze(-1)
            exp_s = score.exp().clamp(min=1e-12)
            denom = torch.zeros(n, 1, device=h.device).scatter_add(0, dst.unsqueeze(-1), exp_s.unsqueeze(-1)) + 1e-9
            alpha = exp_s / denom.squeeze(-1)[dst]
            msg = alpha.unsqueeze(-1) * h_src
            return torch.zeros(n, d, device=h.device).scatter_add(0, dst_2d, msg)
        else:
            msg = h[src]
            agg = torch.zeros(n, d, device=h.device).scatter_add(0, dst_2d, msg)
            cnt = torch.zeros(n, 1, device=h.device).scatter_add(
                0, dst.unsqueeze(-1), torch.ones(E, 1, device=h.device))
            return agg / cnt.clamp(min=1.0)

    def forward(self, x, edge_index):
        h = x
        for layer in range(self.num_layers):
            h_proj = self.f[layer](h)
            agg = self._aggregate(h_proj, edge_index, layer)
            h = self.norm[layer](h_proj + agg)
            h = F.relu(h)
            h = self.dropout(h)
        return h


class LinkSAGE(nn.Module):

    def __init__(self, in_dim, hidden_dim=64, num_layers=2, aggregator='mean',
                 decoder='mlp', dropout=0.1):
        super().__init__()
        self.encoder = GraphSAGEEncoder(in_dim, hidden_dim, num_layers, aggregator, dropout)
        self.decoder = decoder
        if decoder == 'mlp':
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1))
        elif decoder == 'cosine':
            self.scale = nn.Parameter(torch.tensor(5.0))
            self.bias = nn.Parameter(torch.tensor(0.0))
        elif decoder == 'inbatch':
            self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def embed(self, x, edge_index):
        return self.encoder(x, edge_index)

    def forward(self, x, edge_index, u_idx, j_idx, mode='pair'):
        h = self.encoder(x, edge_index)
        m = h[u_idx]                                         # (B, d)
        j = h[j_idx]                                         # (B, d)
        if self.decoder == 'mlp':
            return self.head(torch.cat([m, j], dim=-1)).squeeze(-1)
        elif self.decoder == 'cosine':
            return self.scale * F.cosine_similarity(m, j, dim=-1) + self.bias
        elif self.decoder == 'inbatch':
            m = F.normalize(m, p=2, dim=-1)
            j = F.normalize(j, p=2, dim=-1)
            return self.logit_scale * torch.matmul(m, j.t())  # (B, B)
        return None


def compute_loss(logits, labels, decoder, criterion):
    if decoder == 'inbatch':
        b = logits.size(0)
        target = torch.arange(b, device=logits.device)
        return criterion(logits, target)
    return criterion(logits, labels.float())

class PairDataset(Dataset):

    def __init__(self, u_arr, j_arr, y_arr):
        self.u = torch.tensor(u_arr, dtype=torch.long)
        self.j = torch.tensor(j_arr, dtype=torch.long)
        self.y = torch.tensor(y_arr, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.u[idx], self.j[idx], self.y[idx]


def make_loader(u_ids, j_ids, labels, u_node, j_node, indices, batch_size, shuffle):
    u = np.array([u_node[int(u_ids[k])] for k in indices])
    j = np.array([j_node[int(j_ids[k])] for k in indices])
    y = labels[indices].astype(np.float32)
    return DataLoader(PairDataset(u, j, y), batch_size=batch_size, shuffle=shuffle)

@torch.no_grad()
def evaluate(model, x, edge_index, loader, device, decoder):
    model.eval()
    x = x.to(device)
    edge_index = edge_index.to(device)
    probs, preds, ys = [], [], []
    criterion_ok = decoder != 'inbatch'
    for u, j, y in loader:
        u, j = u.to(device), j.to(device)
        logits = model(x, edge_index, u, j)
        if decoder == 'inbatch':
            prob = torch.sigmoid(torch.diag(logits))
        else:
            prob = torch.sigmoid(logits)
        probs.extend(prob.cpu().numpy().tolist())
        preds.extend((prob >= 0.5).long().cpu().numpy().tolist())
        ys.extend(y.long().numpy().tolist())
    acc = accuracy_score(ys, preds)
    pre = precision_score(ys, preds, zero_division=0)
    rec = recall_score(ys, preds, zero_division=0)
    f1 = f1_score(ys, preds, zero_division=0)
    auc = roc_auc_score(ys, probs) if len(set(ys)) > 1 else 0.5
    return acc, pre, rec, f1, auc


def training(n_epoch, lr, train_loader, val_loader, model, x, edge_index,
             device, decoder, model_name, model_dir, patience=10, min_delta=1e-4,
             log_every=0):
    model.to(device)
    total = sum(p.numel() for p in model.parameters())
    print("\nstart training, total parameter:{:,}\n".format(total))
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    if decoder == 'inbatch':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    best_auc, best_metrics = 0.0, None
    best_state = None
    no_improve = 0
    x = x.to(device)
    edge_index = edge_index.to(device)

    for epoch in range(n_epoch):
        t0 = time.time()
        model.train()
        total_loss, n_batch = 0.0, 0
        for step, (u, j, y) in enumerate(train_loader):
            u, j, y = u.to(device), j.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, edge_index, u, j)
            loss = compute_loss(logits, y, decoder, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item(); n_batch += 1
            if log_every > 0 and (step + 1) % log_every == 0:
                print("  [step {}/{} ep{}] loss={:.4f}".format(
                    step + 1, len(train_loader), epoch + 1, loss.item()))
        avg_loss = total_loss / max(n_batch, 1)
        val = evaluate(model, x, edge_index, val_loader, device, decoder)
        val_auc = val[4]
        print('[Epoch {}: {}/{}] loss={:.5f} val_acc={:.5f} val_pre={:.5f} '
              'val_rec={:.5f} val_f1={:.5f} val_auc={:.5f} time={:.2f}s'.format(
                  epoch + 1, n_batch, len(train_loader), avg_loss,
                  val[0], val[1], val[2], val[3], val_auc, time.time() - t0))
        if val_auc > best_auc + min_delta:
            best_auc = val_auc
            best_metrics = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            print('  save best model, auc={:.4f}'.format(best_auc))
        else:
            no_improve += 1
            print('  no auc improvement ({}/{}), best_auc={:.4f}'.format(no_improve, patience, best_auc))
        if no_improve >= patience:
            print('Early stopping at epoch {}/{}'.format(epoch + 1, n_epoch))
            break

    if best_state is not None:
        os.makedirs(model_dir, exist_ok=True)
        torch.save(best_state, os.path.join(model_dir, "{}.pt".format(model_name)))
        model.load_state_dict(best_state)
    return best_metrics if best_metrics is not None else val


def testing(model, x, edge_index, test_loader, device, decoder):
    return evaluate(model, x, edge_index, test_loader, device, decoder)


def export_embeddings(model, x, edge_index, u_node, j_node, save_path, device='cpu'):
    model.eval()
    with torch.no_grad():
        h = model.embed(x.to(device), edge_index.to(device)).cpu().numpy()
    np.savez(save_path, node_emb=h,
             member_ids=np.array(list(u_node.keys())), job_ids=np.array(list(j_node.keys())))
    print("Embeddings exported to:", save_path, "shape:", h.shape)
    return h


def save_results_to_txt(seed_list, train_metrics, test_metrics, runtime_list, txt_path, extra=None):
    keys = ['acc', 'precision', 'recall', 'f1', 'auc']
    lines = ["============= LinkSAGE - 验证集最优 ==============", "===== 每个种子明细 ====="]
    for seed, tr, rt in zip(seed_list, train_metrics, runtime_list):
        row = "seed={:3d} | ".format(seed) + " | ".join(
            "{}={:.4f}".format(k, v) for k, v in zip(keys, tr)) + " | runtime={}".format(rt)
        lines.append(row)
    lines.append("\n===== 汇总统计（mean ± std） =====")
    for i, k in enumerate(keys):
        arr = np.array([m[i] for m in train_metrics], dtype=float)
        lines.append("{:10s}: {:.4f} ± {:.4f}, all={}".format(k, arr.mean(), arr.std(), arr.tolist()))
    lines.append("")
    lines.append("============= LinkSAGE - 测试集 ==============")
    lines.append("===== 每个种子明细 =====")
    for seed, te in zip(seed_list, test_metrics):
        row = "seed={:3d} | ".format(seed) + " | ".join(
            "{}={:.4f}".format(k, v) for k, v in zip(keys, te))
        lines.append(row)
    lines.append("\n===== 汇总统计（mean ± std） =====")
    for i, k in enumerate(keys):
        arr = np.array([m[i] for m in test_metrics], dtype=float)
        lines.append("{:10s}: {:.4f} ± {:.4f}, all={}".format(k, arr.mean(), arr.std(), arr.tolist()))
    if extra:
        lines.append("")
        lines.append("# " + str(extra))
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    content = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(content + "\n")
    print("保存完成：", txt_path)
    print(content)


def parse_args():
    parser = argparse.ArgumentParser(description="LinkSAGE person-job fit (KDD'24) reproduction")
    parser.add_argument("--seeds", type=str, default="**,**,**")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2, help="GraphSAGE 层数（跳数）")
    parser.add_argument("--aggregator", type=str, default="mean", choices=["mean", "attention"])
    parser.add_argument("--decoder", type=str, default="mlp", choices=["mlp", "cosine", "inbatch"])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=0, help=">0 时只读前 N 行（冒烟）")
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--export-emb", action='store_true', help="训练后导出 GNN embedding")
    parser.add_argument("--gpu", type=int, default=-1,
                        help="指定用哪张 GPU (0/1/...)；默认 -1=自动检测并选用。强制 CPU 用 --no-cuda")
    parser.add_argument("--workers", type=int, default=-1,
                        help="并行进程数；默认 -1=自动(等于可见 GPU 数，多卡时自动把 seed 分到各卡)。1=单进程")
    parser.add_argument("--tag", type=str, default="",
                        help="结果/模型文件名的后缀标签。默认空（单卡）；多卡自动并行时无需填，各卡结果由主进程统一汇总")
    parser.add_argument("--no-cuda", action='store_true', help="强制 CPU（本地调试用）")
    return parser.parse_args()


def _prepare_data(args, verbose=True):
    if verbose:
        print("Loading and encoding dataset:", DATASET_PATH)
    df, feat, user_ids, job_ids, labels, encoders = load_and_encode_data(args.max_samples)
    idx = np.arange(len(df))
    tr_idx, te_idx, va_idx = train_test_val_split_idx(idx, 0.6, 0.2, 0.2)
    g, x, typ, edge_index, u_node, j_node, n_inter = build_hetero_graph(
        df, feat, user_ids, job_ids, labels, tr_idx)
    node_stats, n_edges = g.stats()
    if verbose:
        print("Dataset shape:", df.shape, "| feature dim:", feat.shape[1])
        print("Train/Val/Test:", len(tr_idx), len(va_idx), len(te_idx))
        print("Graph nodes:", node_stats, "| total:", len(node_stats))
        print("Graph edges:", n_edges, "| train interaction edges:", n_inter)
    return dict(x=x, edge_index=edge_index, user_ids=user_ids, job_ids=job_ids,
                labels=labels, u_node=u_node, j_node=j_node,
                tr_idx=tr_idx, va_idx=va_idx, te_idx=te_idx,
                node_stats=node_stats, n_edges=n_edges, n_inter=n_inter)


def _run_seed_group(args, seeds, device, gpu_id, verbose=True):
    data = _prepare_data(args, verbose=verbose)
    x, edge_index = data['x'], data['edge_index']
    user_ids, job_ids, labels = data['user_ids'], data['job_ids'], data['labels']
    u_node, j_node = data['u_node'], data['j_node']
    tr_idx, va_idx, te_idx = data['tr_idx'], data['va_idx'], data['te_idx']
    suffix = "_" + args.tag if args.tag else ""

    out = []
    for seed in seeds:
        setup_seed(seed)
        if verbose:
            print("\n========== 当前种子: {} (GPU {}) ==========".format(seed, gpu_id))
        train_loader = make_loader(user_ids, job_ids, labels, u_node, j_node, tr_idx, args.batch_size, True)
        val_loader = make_loader(user_ids, job_ids, labels, u_node, j_node, va_idx, args.batch_size, False)
        test_loader = make_loader(user_ids, job_ids, labels, u_node, j_node, te_idx, args.batch_size, False)

        model = LinkSAGE(FEAT_DIM, hidden_dim=args.hidden, num_layers=args.layers,
                         aggregator=args.aggregator, decoder=args.decoder, dropout=args.dropout)
        model_name = "linksage_{}_{}_seed{}{}".format(args.aggregator, args.decoder, seed, suffix)
        start = time.time()
        best_val = training(args.epochs, args.lr, train_loader, val_loader, model,
                            x, edge_index, device, args.decoder, model_name, MODEL_DIR,
                            patience=args.patience, log_every=args.log_every)
        rt = time.time() - start
        test = testing(model, x, edge_index, test_loader, device, args.decoder)
        if verbose:
            print("[Test] acc={:.4f} auc={:.4f} p={:.4f} r={:.4f} f1={:.4f}".format(
                test[0], test[4], test[1], test[2], test[3]))
        out.append((seed, best_val, test, rt))
        if args.export_emb:
            export_embeddings(model, x, edge_index, u_node, j_node,
                              os.path.join(MODEL_DIR, "emb_seed{}{}.npz".format(seed, suffix)), device)
    return out, data


def _worker(gpu_id, seeds, args_dict, result_queue):
    try:
        args = argparse.Namespace(**args_dict)
        device = torch.device("cuda:{}".format(gpu_id))
        torch.cuda.set_device(device)
        results, data = _run_seed_group(args, seeds, device, gpu_id, verbose=False)
        # 只回传小对象，避免 pickle 巨大的图张量
        result_queue.put(('ok', gpu_id, results, data['node_stats'],
                          data['n_edges'], data['n_inter']))
    except Exception:
        result_queue.put(('err', gpu_id, traceback.format_exc(), None, None, None))


def _pick_device(args, n_gpu, gpu_id=None):
    if args.no_cuda or n_gpu == 0:
        if not args.no_cuda and n_gpu == 0:
            print("[Warn] 未检测到可用 CUDA，回退到 CPU")
        return torch.device("cpu")
    if gpu_id is None:
        gpu_id = 0 if args.gpu < 0 or args.gpu >= n_gpu else args.gpu
    device = torch.device("cuda:{}".format(gpu_id))
    torch.cuda.set_device(device)
    return device


def main(args):
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    t0 = time.time()

    auto_multi = (not args.no_cuda) and n_gpu >= 2 and len(seeds) >= 2 and args.workers != 1
    if auto_multi:
        n_workers = n_gpu if args.workers < 0 else max(1, min(args.workers, n_gpu))
        groups = [[] for _ in range(n_workers)]
        for i, s in enumerate(seeds):
            groups[i % n_workers].append(s)
        groups = [g for g in groups if g]
        print("Auto multi-GPU: {} GPUs | {} workers | {} seeds -> {}".format(
            n_gpu, len(groups), len(seeds), groups))
        print("(每个进程把整张图完整放到一张卡；GraphSAGE 不做跨卡切图)")

        ctx = mp.get_context('spawn')   # Windows 服务器必须用 spawn（无 fork，且对 CUDA 安全）
        result_queue = ctx.Queue()
        args_dict = vars(args).copy()
        procs = []
        for wid, grp in enumerate(groups):
            p = ctx.Process(target=_worker, args=(wid, grp, args_dict, result_queue))
            p.start()
            procs.append(p)

        collected, meta = [], {}
        for _ in procs:
            msg = result_queue.get()
            if msg[0] == 'err':
                print("[Worker {} ERROR]\n{}".format(msg[1], msg[2]))
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError("worker {} failed".format(msg[1]))
            _, gpu_id, res, node_stats, n_edges, n_inter = msg
            collected.extend(res)
            meta = dict(node_stats=node_stats, n_edges=n_edges, n_inter=n_inter)
        for p in procs:
            p.join()

        order = {s: i for i, s in enumerate(seeds)}
        collected.sort(key=lambda r: order[r[0]])   # 按 seed 原顺序汇总
        seed_list = [r[0] for r in collected]
        val_rows = [r[1] for r in collected]
        test_rows = [r[2] for r in collected]
        runtimes = ["{:.2f}s".format(r[3]) for r in collected]
        node_stats, n_edges, n_inter = meta['node_stats'], meta['n_edges'], meta['n_inter']
        device_str = "cuda:0..{} (auto, {} workers)".format(len(groups) - 1, len(groups))
    else:
        device = _pick_device(args, n_gpu)
        print("Device: {} | visible GPUs: {}".format(device, n_gpu))
        gpu_id = device.index if device.type == 'cuda' else -1
        results, data = _run_seed_group(args, seeds, device, gpu_id, verbose=True)
        seed_list = [r[0] for r in results]
        val_rows = [r[1] for r in results]
        test_rows = [r[2] for r in results]
        runtimes = ["{:.2f}s".format(r[3]) for r in results]
        node_stats, n_edges, n_inter = data['node_stats'], data['n_edges'], data['n_inter']
        device_str = str(device)

    keys = ['acc', 'precision', 'recall', 'f1', 'auc']
    suffix = "_" + args.tag if args.tag else ""
    result_file = os.path.join(MODEL_DIR, "results{}.txt".format(suffix))
    save_results_to_txt(seed_list, val_rows, test_rows, runtimes, result_file,
                        extra="seeds={} epochs={} lr={} batch={} hidden={} layers={} "
                              "agg={} decoder={} device={} graph_nodes={} graph_edges={} "
                              "interaction_edges={} total_time={:.1f}s".format(
                                  seeds, args.epochs, args.lr, args.batch_size, args.hidden,
                                  args.layers, args.aggregator, args.decoder, device_str,
                                  len(node_stats), n_edges, n_inter, time.time() - t0))
    print("\n结果已保存到:", result_file)


if __name__ == '__main__':
    main(parse_args())
