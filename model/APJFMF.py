import random
import re
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder,OneHotEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils import data
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, f1_score
import datetime
import time
from transformers import BertConfig, BertModel, BertTokenizer, BertForMaskedLM
from torch.optim.lr_scheduler import CosineAnnealingLR
import warnings
warnings.filterwarnings('ignore')
from gensim.models import word2vec, Word2Vec

VEC_FEAS_LEN = 16
# 设置随机数种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed if torch.cuda.is_available() else 0)
    torch.cuda.manual_seed_all(seed if torch.cuda.is_available() else 0)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def sparseFeature(feat, feat_num, embed_dim=8):
    return {'feat':feat, 'feat_num':feat_num, 'embed_dim':embed_dim}
def denseFeature(feat):
    return {'feat':feat}
def vecFeature(feat):
    return{'feat':feat}
class FM(nn.Module):
    def __init__(self, latent_dim, fea_num):
        super(FM, self).__init__()
        self.latent_dim = latent_dim
        self.w0 = nn.Parameter(torch.zeros([1, ]))
        self.w1 = nn.Parameter(torch.randn([fea_num, 1]) * 0.01)
        self.w2 = nn.Parameter(torch.randn([fea_num, latent_dim]) * 0.01)
    def forward(self, x):
        first_order = self.w0 + torch.mm(x, self.w1)
        second_order = 0.5 * torch.sum(
            torch.pow(torch.mm(x, self.w2), 2) - torch.mm(torch.pow(x, 2), torch.pow(self.w2, 2)),
            dim=1, keepdim=True)
        return first_order + second_order

class Dnn(nn.Module):
    def __init__(self, hidden_units, dropout=0.):
        super(Dnn, self).__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.skips = nn.ModuleList()
        for in_dim, out_dim in zip(hidden_units[:-1], hidden_units[1:]):
            linear = nn.Linear(in_dim, out_dim)
            nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
            nn.init.zeros_(linear.bias)
            self.layers.append(linear)
            self.norms.append(nn.LayerNorm(out_dim))
            self.skips.append(nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity())
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = x
        for linear, norm, skip in zip(self.layers, self.norms, self.skips):
            h = norm(linear(F.relu(h)) + skip(h))
            h = self.dropout(h)
        return h


class JobUserDataset(data.Dataset):
    def __init__(self, job, user, deepfm, label):
        self.job = job
        self.user = user
        self.deepfm = deepfm
        self.label = label

    def __getitem__(self, idx):
        if self.label is None:
            return self.job[idx], self.user[idx], self.deepfm[idx]
        return self.job[idx], self.user[idx], self.deepfm[idx], self.label[idx]

    def __len__(self):
        return len(self.job)


class APJFMF_entity(nn.Module):
    """实体塔：DeepFM(wide + deep) 输出 raw logit 与 64 维高维表示。
    """
    def __init__(self, feature_columns, hidden_units, dnn_dropout=0.):
        super(APJFMF_entity, self).__init__()
        self.dense_feature_cols, self.sparse_feature_cols = feature_columns
        self.n_dense = len(self.dense_feature_cols)
        self.n_sparse = len(self.sparse_feature_cols)
        print(self.sparse_feature_cols)

        self.embed_layers = nn.ModuleDict({
            'embed_' + str(i): nn.Embedding(num_embeddings=feat['feat_num'], embedding_dim=feat['embed_dim'])
            for i, feat in enumerate(self.sparse_feature_cols)
        })

        self.fea_num = self.n_dense + sum(one['embed_dim'] for one in self.sparse_feature_cols)
        self.vec_feas_len = VEC_FEAS_LEN
        self.fea_num += self.vec_feas_len + self.vec_feas_len // 2 + 1
        hidden_units = [self.fea_num] + list(hidden_units)

        self.input_norm = nn.LayerNorm(self.fea_num)
        self.fm = FM(self.sparse_feature_cols[0]['embed_dim'], self.fea_num)
        self.dnn_network = Dnn(hidden_units, dnn_dropout)
        self.nn_final_linear = nn.Linear(hidden_units[-1], 1)
        self.dnn_skip = nn.Linear(self.fea_num, hidden_units[-1])
        self.entity_proj = nn.Sequential(
            nn.Linear(hidden_units[-1], 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dnn_dropout)
        )

    def forward(self, x):
        n_dense, n_sparse = self.n_dense, self.n_sparse
        dense_inputs = x[:, :n_dense]
        sparse_inputs = x[:, n_dense:n_dense + n_sparse].long()
        vec_inputs = x[:, n_dense + n_sparse:]
        self.vec_feas_len = vec_inputs.size(1)

        sparse_embeds = torch.cat(
            [self.embed_layers['embed_' + str(i)](sparse_inputs[:, i]) for i in range(n_sparse)],
            dim=-1)
        skill_job, skill_user = vec_inputs.chunk(2, dim=1)
        skill_diff = skill_job - skill_user
        skill_cos = F.cosine_similarity(skill_job, skill_user, dim=1, eps=1e-8).unsqueeze(1)
        raw_x = torch.cat([sparse_embeds, dense_inputs, vec_inputs, skill_diff, skill_cos], dim=-1)

        wide_outputs = self.fm(raw_x)
        dnn_feat = self.dnn_network(self.input_norm(raw_x)) + self.dnn_skip(raw_x)
        deep_outputs = self.nn_final_linear(dnn_feat)
        entity_logit = torch.add(wide_outputs, deep_outputs)
        h_entity = self.entity_proj(dnn_feat)
        return entity_logit, h_entity


class SentenceValidity(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
        nn.init.constant_(self.net[-1].bias, 1.0)

    def forward(self, x):
        return torch.sigmoid(self.net(x).squeeze(-1)).clamp(min=1e-4)


class MaskedSelfAttentionPool(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.validity = SentenceValidity(dim)
        self.score = nn.Sequential(
            nn.Linear(dim, max(16, dim // 4)),
            nn.Tanh(),
            nn.Linear(max(16, dim // 4), 1)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        valid = self.validity(x)
        logits = self.score(x).squeeze(-1) + torch.log(valid)
        a = self.dropout(F.softmax(logits, dim=1))
        return (x * a.unsqueeze(-1)).sum(dim=1)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.dim_head = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in, kv_in, kv_valid=None):
        B, Lq, D = q_in.shape
        Lk = kv_in.size(1)
        Q = self.q_proj(q_in).view(B, Lq, self.num_heads, self.dim_head).transpose(1, 2)
        K = self.k_proj(kv_in).view(B, Lk, self.num_heads, self.dim_head).transpose(1, 2)
        V = self.v_proj(kv_in).view(B, Lk, self.num_heads, self.dim_head).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * (self.dim_head ** -0.5)  # [B,H,Lq,Lk]
        if kv_valid is not None:
            v = kv_valid.clamp(min=1e-4)                                          # [B,Lk]
            bias = torch.log(v)                                                   # [B,Lk]
            scores = scores + bias.view(B, 1, 1, Lk)
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Lq, D)
        out = self.norm1(q_in + self.drop(self.out_proj(ctx)))
        out = self.norm2(out + self.drop(self.ffn(out)))
        return out


def sentence_matching_stats(job_vecs, user_vecs, job_valid, user_valid):
    a = F.normalize(job_vecs, dim=-1)
    b = F.normalize(user_vecs, dim=-1)
    sim = torch.bmm(a, b.transpose(1, 2))
    mask = (job_valid.unsqueeze(2) * user_valid.unsqueeze(1))
    sim_masked = sim + (1.0 - mask) * (-1e4)
    max_j = sim_masked.max(dim=2).values.clamp(min=-1.0)
    max_u = sim_masked.max(dim=1).values.clamp(min=-1.0)
    w_j = F.softmax(max_j + torch.log(job_valid), dim=1)
    w_u = F.softmax(max_u + torch.log(user_valid), dim=1)
    s_max_j = (max_j * w_j).sum(dim=1, keepdim=True)
    s_max_u = (max_u * w_u).sum(dim=1, keepdim=True)
    denom = mask.sum(dim=(1, 2)).clamp(min=1.0)
    s_mean = (sim * mask).sum(dim=(1, 2)).div(denom).unsqueeze(1)
    return torch.cat([s_max_j, s_max_u, s_mean], dim=1)


class APJFMF_text(nn.Module):
    """文本塔：SimCSE 句向量 -> BiLSTM(+LayerNorm/残差) -> 交叉注意力与自注意力 -> 匹配特征。
    """
    def __init__(self, lstm_dim, lstm_hd_size, num_lstm_layers, dropout):
        super(APJFMF_text, self).__init__()
        self.out_dim = lstm_hd_size * 2

        self.user_biLSTM = nn.LSTM(
            input_size=lstm_dim, hidden_size=lstm_hd_size,
            num_layers=num_lstm_layers, batch_first=True, bidirectional=True)
        self.job_biLSTM = nn.LSTM(
            input_size=lstm_dim, hidden_size=lstm_hd_size,
            num_layers=num_lstm_layers, batch_first=True, bidirectional=True)
        self.job_lstm_skip = nn.Linear(lstm_dim, self.out_dim)
        self.user_lstm_skip = nn.Linear(lstm_dim, self.out_dim)
        self.job_lstm_norm = nn.LayerNorm(self.out_dim)
        self.user_lstm_norm = nn.LayerNorm(self.out_dim)

        self.job_cross = CrossAttentionBlock(self.out_dim, num_heads=4, dropout=dropout)
        self.user_cross = CrossAttentionBlock(self.out_dim, num_heads=4, dropout=dropout)
        self.job_pool = MaskedSelfAttentionPool(self.out_dim, dropout=dropout)
        self.user_pool = MaskedSelfAttentionPool(self.out_dim, dropout=dropout)
        self.job_validity = SentenceValidity(self.out_dim)
        self.user_validity = SentenceValidity(self.out_dim)

        feat_dim = self.out_dim * 8 + 3
        self.norm = nn.LayerNorm(feat_dim)
        self.text_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, job, user):
        # BiLSTM + 残差归一化
        job_raw, _ = self.job_biLSTM(job)
        user_raw, _ = self.user_biLSTM(user)
        job_vecs = self.job_lstm_norm(job_raw + self.job_lstm_skip(job))
        user_vecs = self.user_lstm_norm(user_raw + self.user_lstm_skip(user))

        job_valid = self.job_validity(job_vecs)
        user_valid = self.user_validity(user_vecs)

        job_cross = self.job_cross(job_vecs, user_vecs, user_valid)
        user_cross = self.user_cross(user_vecs, job_vecs, job_valid)

        gjj = self.job_pool(job_cross)
        grr = self.user_pool(user_cross)
        gj = self.job_pool(job_vecs)
        gr = self.user_pool(user_vecs)

        match_stats = sentence_matching_stats(job_vecs, user_vecs, job_valid, user_valid)
        x = torch.cat([gjj, grr, gjj - grr, gjj * grr,
                       gj, gr, gj - gr, gj * gr, match_stats], dim=1)
        x = self.norm(x)
        text_logit = self.text_head(x)
        h_text = self.text_proj(x)
        return text_logit, h_text


class APJFMF_connect(nn.Module):
    #双塔 + 特征级跨模态 logit 融合。
    def __init__(self, lstm_dim, lstm_hd_size, num_lstm_layers, vec_size_2, dropout,
                 feature_columns, hidden_units, dnn_dropout):
        super(APJFMF_connect, self).__init__()
        self.text_layer = APJFMF_text(lstm_dim, lstm_hd_size, num_lstm_layers, dropout)
        self.entity_layer = APJFMF_entity(feature_columns, hidden_units, dnn_dropout)

        self.fuse_head = nn.Sequential(
            nn.Linear(64 * 4, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )
        self.logit_weights = nn.Parameter(torch.zeros(3))
        self.aux_loss_weight = 0.2
        self.best_threshold = 0.5

    def forward(self, job, user, x):
        text_logit, h_text = self.text_layer(job, user)
        entity_logit, h_entity = self.entity_layer(x)

        inter = torch.cat([h_text, h_entity, h_text - h_entity, h_text * h_entity], dim=1)
        fuse_logit = self.fuse_head(inter)

        logits = torch.stack([text_logit, entity_logit, fuse_logit], dim=1)
        w = F.softmax(self.logit_weights, dim=0).view(1, 3, 1)
        final_logit = (logits * w).sum(dim=1)
        out = torch.sigmoid(final_logit)
        aux_logits = torch.cat([text_logit, entity_logit, fuse_logit], dim=1)  # [B,3]
        return out.squeeze(1), aux_logits


def safe_auc(y_true, y_score):
    try:
        if len(np.unique(y_true)) < 2:
            return 0.5
        return roc_auc_score(y_true, y_score)
    except ValueError:
        return 0.5


def find_best_threshold(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    best_acc = accuracy_score(y_true, (y_score >= 0.5).astype(int))
    best_th = 0.5
    for th in np.arange(0.30, 0.701, 0.01):
        th = float(th)
        acc = accuracy_score(y_true, (y_score >= th).astype(int))
        if acc > best_acc + 1e-12:
            best_acc, best_th = acc, th
    return best_th


def training(n_epoch, lr, train, valid, model, device, model_name, model_dir="./"):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\nstart training, total parameter:{}, trainable:{}\n".format(total, trainable))
    model.to(device)
    model.train()

    criterion = nn.BCELoss()
    aux_criterion = nn.BCEWithLogitsLoss()
    t_batch = len(train)
    v_batch = len(valid)

    text_params = list(model.text_layer.parameters())
    text_ids = {id(p) for p in text_params}
    other_params = [p for p in model.parameters() if id(p) not in text_ids]
    optimizer = optim.AdamW([
        {'params': text_params, 'lr': lr * 0.3, 'weight_decay': 1e-4},
        {'params': other_params, 'lr': lr, 'weight_decay': 1e-4},
    ])
    print('[优化器] 文本塔 lr={}, 实体/融合头 lr={}'.format(lr * 0.3, lr))
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=n_epoch, eta_min=0, last_epoch=-1)

    best_acc, best_precision, best_recall, best_f1, best_auc = 0, 0, 0, 0, 0
    best_threshold = 0.5
    aux_weight = getattr(model, 'aux_loss_weight', 0.2)
    aux_weights = torch.tensor([1.0, 0.5, 0.5], device=device)

    for epoch in range(n_epoch):
        start_time = time.time()
        total_loss = 0.0
        pred_label, pred_score, y_label = [], [], []
        for i, (jobs, users, entities, labels) in enumerate(train):
            jobs = jobs.to(torch.float32).to(device)
            users = users.to(torch.float32).to(device)
            entities = entities.to(torch.float32).to(device)
            labels = labels.to(torch.float32).to(device)

            optimizer.zero_grad()
            outputs, aux_logits = model(jobs, users, entities)
            aux_loss = (F.binary_cross_entropy_with_logits(aux_logits, labels.unsqueeze(1).expand_as(aux_logits),
                                                           reduction='none') * aux_weights).mean()
            loss = criterion(outputs, labels) + aux_weight * aux_loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

            batch_scores = list(outputs.cpu().detach().numpy().flatten())
            pred_score.extend(batch_scores)
            pred_label.extend([0 if p < 0.5 else 1 for p in batch_scores])
            y_label.extend(list(labels.cpu().detach().numpy().flatten()))
        train_losses = total_loss / t_batch
        train_acc = accuracy_score(y_label, pred_label)
        train_precision = precision_score(y_label, pred_label, zero_division=0)
        train_recall = recall_score(y_label, pred_label, zero_division=0)
        train_auc = safe_auc(y_label, pred_score)
        train_f1 = f1_score(y_label, pred_label, zero_division=0)
        print('[ Epoch{}: {}/{}] '.format(epoch + 1, i + 1, t_batch))
        print('\nTrain | Loss:{:.5f} ACC:{:.5f} Precision:{:.5f} Recall:{:.5f} AUC:{:.5f} F1:{:.5f} '
              'grad_norm:{:.4f} score_std:{:.4f} Time:{:.6f}'.format(
                  train_losses, train_acc, train_precision, train_recall, train_auc, train_f1,
                  float(grad_norm), float(np.std(pred_score)), time.time() - start_time))

        # evaluation
        model.eval()
        with torch.no_grad():
            pred_label, pred_score, y_label = [], [], []
            total_loss = 0.0
            for i, (jobs, users, entities, labels) in enumerate(valid):
                jobs = jobs.to(torch.float32).to(device)
                users = users.to(torch.float32).to(device)
                entities = entities.to(torch.float32).to(device)
                labels = labels.to(torch.float32).to(device)

                outputs, _ = model(jobs, users, entities)
                total_loss += criterion(outputs, labels).item()
                batch_scores = list(outputs.cpu().detach().numpy().flatten())
                pred_score.extend(batch_scores)
                pred_label.extend([0 if p < 0.5 else 1 for p in batch_scores])
                y_label.extend(list(labels.cpu().detach().numpy().flatten()))
            val_losses = total_loss / v_batch
            val_acc = accuracy_score(y_label, pred_label)
            val_precision = precision_score(y_label, pred_label, zero_division=0)
            val_recall = recall_score(y_label, pred_label, zero_division=0)
            val_auc = safe_auc(y_label, pred_score)
            val_f1 = f1_score(y_label, pred_label, zero_division=0)
            print('\nVal | Loss:{:.5f} ACC:{:.5f} Precision:{:.5f} Recall:{:.5f} AUC:{:.5f} F1:{:.5f} '
                  'score_std:{:.4f} Time:{:.6f}'.format(
                      val_losses, val_acc, val_precision, val_recall, val_auc, val_f1,
                      float(np.std(pred_score)), time.time() - start_time))

            if val_auc > best_auc + 1e-4:
                best_auc = val_auc
                best_acc = val_acc
                best_precision = val_precision
                best_recall = val_recall
                best_f1 = val_f1
                best_threshold = find_best_threshold(y_label, pred_score)
                model.best_threshold = best_threshold
                torch.save(model, "{}/{}.model".format(model_dir, model_name))
                print('save model with auc: {:.4f}, acc: {:.4f}, recall: {:.4f}, threshold: {:.3f}'.format(
                    best_auc, best_acc, best_recall, best_threshold))
        print('------------------------------------------------------')
        lr_scheduler.step()
        model.train()
    model.best_threshold = best_threshold
    print('[阈值] 验证集搜索得到最优分类阈值 = {:.3f}'.format(best_threshold))
    return best_acc, best_precision, best_recall, best_f1, best_auc
def testing(model, test_loader, device=None, threshold=None):
    pred_label, pred_score, y_label = [], [], []
    if threshold is None:
        threshold = getattr(model, 'best_threshold', 0.5)
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for i, (jobs, users, entities, labels) in enumerate(test_loader):
            jobs = jobs.to(torch.float32).to(device)
            users = users.to(torch.float32).to(device)
            entities = entities.to(torch.float32).to(device)
            labels = labels.to(torch.float32).to(device)

            outputs, _ = model(jobs, users, entities)
            batch_scores = list(outputs.cpu().detach().numpy().flatten())
            pred_score.extend(batch_scores)
            pred_label.extend([0 if p < threshold else 1 for p in batch_scores])
            y_label.extend(list(labels.cpu().detach().numpy().flatten()))

        test_acc = accuracy_score(y_label, pred_label)
        test_precision = precision_score(y_label, pred_label, zero_division=0)
        test_recall = recall_score(y_label, pred_label, zero_division=0)
        test_auc = safe_auc(y_label, pred_score)
        test_f1 = f1_score(y_label, pred_label, zero_division=0)
    return test_acc, test_auc, test_precision, test_recall, test_f1
def save_results_to_txt(seed_list, test_acc_list, test_precision_list,
                         test_recall_list, test_f1_list, test_auc_list,
                         runtime_list, txt_path, state):
    lines = []
    if state=='train':
        lines.append("============= 这是验证集的结果 ==============")
    else:
        lines.append("============= 这是测试集的结果 ==============")
    lines.append("===== 每个种子明细 =====")
    for seed, acc, p, r, f1, auc, runtime in zip(seed_list, test_acc_list, test_precision_list,
                                         test_recall_list, test_f1_list, test_auc_list, runtime_list):
        lines.append(f"seed={seed:3d} | acc={acc:.4f} | precision={p:.4f} | recall={r:.4f} | f1={f1:.4f} | auc={auc:.4f} | runtime={runtime}")

    lines.append("\n===== 汇总统计（mean ± std） =====")
    metrics = [
        ("acc", test_acc_list),
        ("precision", test_precision_list),
        ("recall", test_recall_list),
        ("f1", test_f1_list),
        ("auc", test_auc_list),
    ]
    for name, lst in metrics:
        mean_val = np.mean(lst)
        std_val = np.std(lst)
        lines.append(f"{name:10s}: {mean_val:.4f} ± {std_val:.4f}, all={lst}")

    content = "\n".join(lines)
    with open(txt_path, "a", encoding="utf-8") as f:
        f.write(content)
    print("保存完成：", txt_path)
    print(content)

if __name__ == '__main__':
    seed_list=[] #set seeds
    filepath = '../dataset/raw_data.csv'
    dataset = pd.read_csv(filepath,dtype = {'JobID': 'str', 'UserID': 'str', 'label': 'str'})
    skill_job = dataset['skill_entity_en_job'].values
    skill_user = dataset['skill_entity_en_user'].values

    skill_job_emb = []
    for skills in skill_job:
        skill_job_emb.append(skills.split(','))
    dataset['skill_job'] = skill_job_emb

    skill_user_emb = []
    for skills in skill_user:
        skill_user_emb.append(skills.split(','))
    dataset['skill_user'] = skill_user_emb
    text_array = skill_job_emb + skill_user_emb

    w2v_model = Word2Vec.load('../model/word2vec_all.model')

    word_present_list = list(w2v_model.wv.index_to_key)
    dataset['skill_job'] = dataset['skill_job'].apply(lambda x:[i for i in x if i in word_present_list])
    dataset['skill_user'] = dataset['skill_user'].apply(lambda x:[i for i in x if i in word_present_list])
    dataset['skill_job'] = dataset['skill_job'].apply(lambda x: np.mean([np.array(w2v_model.wv[i]).reshape(1,8) for i in x], axis=0))
    dataset['skill_user'] = dataset['skill_user'].apply(lambda x: np.mean([np.array(w2v_model.wv[i]).reshape(1,8) for i in x], axis=0))

    skill_user_1 = []
    skill_user_2 = []
    skill_user_3 = []
    skill_user_4 = []
    skill_user_5 = []
    skill_user_6 = []
    skill_user_7 = []
    skill_user_8 = []

    skill_job_1 = []
    skill_job_2 = []
    skill_job_3 = []
    skill_job_4 = []
    skill_job_5 = []
    skill_job_6 = []
    skill_job_7 = []
    skill_job_8 = []

    for i in range(len(dataset)):
        try:
            skill_job_embedding = dataset.loc[i, 'skill_job'][0].tolist()
            skill_job_1.append(skill_job_embedding[0])
            skill_job_2.append(skill_job_embedding[1])
            skill_job_3.append(skill_job_embedding[2])
            skill_job_4.append(skill_job_embedding[3])
            skill_job_5.append(skill_job_embedding[4])
            skill_job_6.append(skill_job_embedding[5])
            skill_job_7.append(skill_job_embedding[6])
            skill_job_8.append(skill_job_embedding[7])
        except:
            skill_job_1.append(0)
            skill_job_2.append(0)
            skill_job_3.append(0)
            skill_job_4.append(0)
            skill_job_5.append(0)
            skill_job_6.append(0)
            skill_job_7.append(0)
            skill_job_8.append(0)
        skill_user_embedding = dataset.loc[i, 'skill_user'][0].tolist()
        skill_user_1.append(skill_user_embedding[0])
        skill_user_2.append(skill_user_embedding[1])
        skill_user_3.append(skill_user_embedding[2])
        skill_user_4.append(skill_user_embedding[3])
        skill_user_5.append(skill_user_embedding[4])
        skill_user_6.append(skill_user_embedding[5])
        skill_user_7.append(skill_user_embedding[6])
        skill_user_8.append(skill_user_embedding[7])

    dataset['skill_user_1'] = skill_user_1
    dataset['skill_user_2'] = skill_user_2
    dataset['skill_user_3'] = skill_user_3
    dataset['skill_user_4'] = skill_user_4
    dataset['skill_user_5'] = skill_user_5
    dataset['skill_user_6'] = skill_user_6
    dataset['skill_user_7'] = skill_user_7
    dataset['skill_user_8'] = skill_user_8

    dataset['skill_job_1'] = skill_job_1
    dataset['skill_job_2'] = skill_job_2
    dataset['skill_job_3'] = skill_job_3
    dataset['skill_job_4'] = skill_job_4
    dataset['skill_job_5'] = skill_job_5
    dataset['skill_job_6'] = skill_job_6
    dataset['skill_job_7'] = skill_job_7
    dataset['skill_job_8'] = skill_job_8

    # 稠密特征
    dense_feas = ['岗位薪资下限(K)','岗位薪资上限(K)','work_length','总分','岗位招聘人数']
    # 文本特征
    vec_feas = ['skill_job_1','skill_job_2','skill_job_3','skill_job_4',
                'skill_job_5','skill_job_6','skill_job_7','skill_job_8',
                'skill_user_1','skill_user_2','skill_user_3','skill_user_4',
                'skill_user_5','skill_user_6','skill_user_7','skill_user_8']
    text_feas = ['岗位名称', '岗位描述', 'experience']
    # 稀疏特征
    sparse_feas_user = ['UserID','性别','专业']
    sparse_feas_job = ['JobID','企业融资阶段','企业人员规模','企业休息时间','企业加班情况','岗位一级类别','岗位三级类别','岗位工作经验','岗位招聘类型'] # '岗位二级类别'
    sparse_feas_match = ['match_degree','match_loc_job','match_loc_corp']
    sparse_feas = sparse_feas_user + sparse_feas_job + sparse_feas_match
    embed_dim = 8
    feature_columns = ([[denseFeature(feat) for feat in dense_feas]]
                       +[[sparseFeature(feat, len(dataset[feat].unique()),
                                        embed_dim=embed_dim) for feat in sparse_feas]])
    VEC_FEAS_LEN = len(vec_feas)
    # 设置模型参数
    hidden_units = [128, 64, 32]
    dnn_dropout = 0.2

    lstm_dim = 768
    lstm_hd_size = 128
    num_lstm_layers = 1
    dropout = 0.2
    vec_size_2 = 32

    # 训练参数
    epoch = 40
    lr = 0.001
    batch_size = 32
    model_dir = 'APJFMF'  # change with your model save path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = torch.load("../dataset/train.dataset")
    val_dataset = torch.load("../dataset/val.dataset")
    test_dataset = torch.load("../dataset/test.dataset")

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    test_acc_list, test_precision_list, test_recall_list, test_f1_list, test_auc_list = [], [], [], [], []
    train_acc_list, train_precision_list, train_recall_list, train_f1_list, train_auc_list = [], [], [], [], []
    train_runtime_list, test_runtime_list = [], []
    for seed in seed_list:
        print(f"\n========== 当前种子: {seed} ==========")
        setup_seed(seed)
        model_name = "APJFMF_seed_"+str(seed)

        APJFMF_model = APJFMF_connect(lstm_dim, lstm_hd_size, num_lstm_layers, vec_size_2, dropout,
                                      feature_columns, hidden_units, dnn_dropout)

        start = time.perf_counter()
        best_acc, best_precision, best_recall, best_f1, best_auc = training(
            epoch, lr, train_loader, val_loader, APJFMF_model, device, model_name, model_dir)
        end = time.perf_counter()
        t = end - start
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        print('best_acc',best_acc)
        print('best_precision',best_precision)
        print('best_recall',best_recall)
        print('best_f1',best_f1)
        print('best_auc',best_auc)
        print('traing time: ', str(h) + 'h' + str(m) + 'm' + str(s) + 's')
        train_acc_list.append(best_acc)
        train_precision_list.append(best_precision)
        train_recall_list.append(best_recall)
        train_f1_list.append(best_f1)
        train_auc_list.append(best_auc)
        train_runtime_list.append(str(h) + 'h' + str(m) + 'm' + str(s) + 's')

        start = time.perf_counter()
        saved_model = torch.load(model_dir+'/'+ model_name +'.model', map_location=device)
        test_acc, test_auc, test_precision, test_recall, test_f1 = testing(saved_model, test_loader, device)
        end = time.perf_counter()

        print('test_acc', test_acc)
        print('test_precision', test_precision)
        print('test_recall', test_recall)
        print('test_f1', test_f1)
        print('test_auc', test_auc)
        print('testing time: ', str(end-start))
        test_acc_list.append(test_acc)
        test_precision_list.append(test_precision)
        test_recall_list.append(test_recall)
        test_f1_list.append(test_f1)
        test_auc_list.append(test_auc)
        test_runtime_list.append(str(end - start))
    result_path = model_dir + '/results.txt'
    save_results_to_txt(seed_list, train_acc_list, train_precision_list, train_recall_list, train_f1_list,
                        train_auc_list,
                        train_runtime_list, result_path, 'train')
    save_results_to_txt(seed_list, test_acc_list, test_precision_list, test_recall_list, test_f1_list, test_auc_list,
                        test_runtime_list, result_path, 'test')
