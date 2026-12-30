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

# 设置随机数种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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
        second_order = 1/2 * torch.sum(torch.pow(torch.mm(x, self.w2), 2) - torch.mm(torch.pow(x, 2), torch.pow(self.w2, 2)), dim=1, keepdim=True)
        return first_order + second_order

class Dnn(nn.Module):
    def __init__(self, hidden_units, dropout=0.):
        super(Dnn, self).__init__()
        self.dnn_network = nn.ModuleList([nn.Linear(layer[0], layer[1]) for layer in list(zip(hidden_units[:-1], hidden_units[1:]))])
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        for linear in self.dnn_network:
            x = linear(x)
            x = F.relu(x)
        x = self.dropout(x)
        return x
class DeepFM(nn.Module):
    def __init__(self, feature_columns, hidden_units, dnn_dropout=0.):
        super(DeepFM, self).__init__()
        self.dense_feature_cols, self.sparse_feature_cols = feature_columns
        print(self.sparse_feature_cols)

        # embedding
        self.embed_layers = nn.ModuleDict({
            'embed_' + str(i): nn.Embedding(num_embeddings=feat['feat_num'], embedding_dim=feat['embed_dim']) for
            i, feat in enumerate(self.sparse_feature_cols)
        })

        self.fea_num = len(self.dense_feature_cols)
        for one in self.sparse_feature_cols:
            self.fea_num += one["embed_dim"]
        self.fea_num += len(vec_feas)
        hidden_units = [self.fea_num] + list(hidden_units)

        self.fm = FM(self.sparse_feature_cols[0]['embed_dim'], self.fea_num)
        self.dnn_network = Dnn(hidden_units, dnn_dropout)
        self.nn_final_linear = nn.Linear(hidden_units[-1], 1)

    def forward(self, x):
        dense_inputs, sparse_inputs= x[:, :len(self.dense_feature_cols)], x[:, len(self.dense_feature_cols):len(self.dense_feature_cols) + 15]
        vec_inputs=x[:,len(self.dense_feature_cols) + 15:]
        sparse_inputs = sparse_inputs.long()
        sparse_embeds = [self.embed_layers['embed_' + str(i)](sparse_inputs[:, i]) for i in range(sparse_inputs.shape[1])]     #for i in range(10)   0-9
        sparse_embeds = torch.cat(sparse_embeds, dim=-1)
        x = torch.cat([sparse_embeds, dense_inputs, vec_inputs], dim=-1)
        # Wide
        wide_outputs = self.fm(x)
        # deep
        deep_outputs = self.nn_final_linear(self.dnn_network(x))

        outputs = torch.add(wide_outputs, deep_outputs)
        return outputs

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
    def __init__(self, feature_columns, hidden_units, dnn_dropout=0.):
        super(APJFMF_entity, self).__init__()
        self.dense_feature_cols, self.sparse_feature_cols = feature_columns
        print(self.sparse_feature_cols)

        # embedding
        self.embed_layers = nn.ModuleDict({
            'embed_' + str(i): nn.Embedding(num_embeddings=feat['feat_num'], embedding_dim=feat['embed_dim']) for
            i, feat in enumerate(self.sparse_feature_cols)
        })

        self.fea_num = len(self.dense_feature_cols)
        for one in self.sparse_feature_cols:
            self.fea_num += one["embed_dim"]
        self.fea_num += len(vec_feas) + len(vec_feas) // 2 + 1
        hidden_units = [self.fea_num] + list(hidden_units)

        self.fm = FM(self.sparse_feature_cols[0]['embed_dim'], self.fea_num)
        self.dnn_network = Dnn(hidden_units, dnn_dropout)
        self.nn_final_linear = nn.Linear(hidden_units[-1], 1)
        self.entity_proj = nn.Linear(hidden_units[-1], 64)

    def forward(self, x):
        dense_inputs, sparse_inputs= x[:, :len(self.dense_feature_cols)], x[:, len(self.dense_feature_cols):len(self.dense_feature_cols) + 15]
        vec_inputs=x[:,len(self.dense_feature_cols) + 15:]
        sparse_inputs = sparse_inputs.long()
        sparse_embeds = [self.embed_layers['embed_' + str(i)](sparse_inputs[:, i]) for i in range(sparse_inputs.shape[1])]     #for i in range(10)   0-9
        sparse_embeds = torch.cat(sparse_embeds, dim=-1)
        skill_job, skill_user = vec_inputs.chunk(2, dim=1)
        skill_diff = skill_job - skill_user
        skill_cos = F.cosine_similarity(skill_job, skill_user, dim=1, eps=1e-8).unsqueeze(1)
        x = torch.cat([sparse_embeds, dense_inputs, vec_inputs, skill_diff, skill_cos], dim=-1)
        # Wide
        wide_outputs = self.fm(x)
        # deep
        dnn_feat = self.dnn_network(x)
        deep_outputs = self.nn_final_linear(dnn_feat)
        outputs = torch.add(wide_outputs, deep_outputs)
        h_entity = self.entity_proj(dnn_feat)
        return outputs, h_entity

class MLP(nn.Module):
    def __init__(self, input_size, output_size, dropout):
        super(MLP, self).__init__()
        hidden = 16 if input_size == 1 else input_size
        self.fc1 = nn.Linear(input_size, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, output_size)
        self.skip = nn.Linear(input_size, output_size)
        for layer in (self.fc1, self.fc2, self.skip):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.act = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h = self.dropout(self.act(self.fc1(x)))
        return self.sigmoid(self.fc2(h) + self.skip(x))

class SelfAttentionEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1, bias=False),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        a = self.attn(x)
        x = (x * a).sum(dim=1)
        return x

class Attention_layer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = SelfAttentionEncoder(dim) # * 2

    def forward(self, x):
        g = self.attn(x)
        return g

class CoAttentionEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.U = nn.Linear(dim, dim, bias=False)
        self.attn = nn.Sequential(
            nn.Tanh(),
            nn.Linear(dim, 1, bias=False),
            nn.Softmax(dim=0)
        )

    def forward(self, x, s):
        s = s.permute(1, 0, 2)
        y = torch.cat([self.attn(self.W(x.permute(1, 0, 2)) + self.U( _.expand(x.shape[1], _.shape[0], _.shape[1]) ) ).permute(2, 0, 1) for _ in s ]).permute(2, 0, 1)
        sr = torch.cat([torch.mm(y[i], _).unsqueeze(0) for i, _ in enumerate(x)])
        sr = torch.mean(sr, dim=1)
        return sr

class CoAttention_layer(nn.Module):
    def __init__(self, dim, hd_size):
        super().__init__()
        self.co_attn = CoAttentionEncoder(dim)
        self.biLSTM = nn.LSTM(
            input_size=dim,
            hidden_size=hd_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.self_attn = SelfAttentionEncoder(dim) # * 2

    def forward(self, x, s):
        s = s.unsqueeze(2)
        s = s.permute(1, 0, 2, 3)
        sr = torch.cat([self.co_attn(x, _).unsqueeze(0) for _ in s])
        c = sr.permute(1, 0, 2)
        g = self.self_attn(c)
        return g


class APJFMF_text(nn.Module):
    def __init__(self, lstm_dim, lstm_hd_size, num_lstm_layers, dropout):  # , dropout
        super(APJFMF_text, self).__init__()
        self.user_biLSTM = nn.LSTM(
            input_size=lstm_dim,
            hidden_size=lstm_hd_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True
        )

        self.job_biLSTM = nn.LSTM(
            input_size=lstm_dim,
            hidden_size=lstm_hd_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True
        )

        self.job_layer_1 = Attention_layer(lstm_hd_size * 2)  # , lstm_hd_size
        self.job_layer_2 = CoAttention_layer(lstm_hd_size * 2, lstm_hd_size)

        self.user_layer_1 = Attention_layer(lstm_hd_size * 2)  # , lstm_hd_size
        self.user_layer_2 = CoAttention_layer(lstm_hd_size * 2, lstm_hd_size)

        self.mlp = MLP(
            input_size=lstm_hd_size * 2 * 8,
            output_size=1,
            dropout=dropout
        )
        self.liner_layer = nn.Linear(lstm_hd_size * 2 * 8, 1)
        self.norm = nn.LayerNorm(lstm_hd_size * 2 * 8)
        self.text_proj = nn.Sequential(
            nn.Linear(lstm_hd_size * 2 * 8, 64),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, job, user):
        # LSTM part
        user_vecs = self.user_biLSTM(user)[0]
        job_vecs = self.job_biLSTM(job)[0]

        # attention part
        gj = self.job_layer_1(job_vecs)
        gr = self.user_layer_1(user_vecs)

        # coAttention part
        gjj = self.job_layer_2(job_vecs, user_vecs)
        grr = self.user_layer_2(user_vecs, job_vecs)

        # concat the vectors
        x = torch.cat([gjj, grr, gjj - grr, gjj * grr, gj, gr, gj - gr, gj * gr], axis=1)
        x = self.norm(x)
        text_vec = self.mlp(x)
        text_logit = self.liner_layer(x)
        h_text = self.text_proj(x)
        return text_vec, text_logit, h_text

class APJFMF_connect(nn.Module):
    def __init__(self, lstm_dim, lstm_hd_size, num_lstm_layers, vec_size_2, dropout, feature_columns, hidden_units, dnn_dropout):
        super(APJFMF_connect, self).__init__()

        self.mlp = MLP(
            input_size=1,
            output_size=1,
            dropout= 0.7
        )
        self.atten_layer = Attention_layer(1)
        self.linear_layer = nn.Linear(2,1)
        self.text_layer = APJFMF_text(lstm_dim, lstm_hd_size, num_lstm_layers, dropout)
        self.entity_layer = APJFMF_entity(feature_columns, hidden_units, dnn_dropout)
        self.fuse_head = nn.Sequential(
            nn.Linear(64 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.aux_loss_weight = 0.2  # 辅助文本损失权重

    def forward(self, job, user, x):
        text_vec, text_logit, h_text = self.text_layer(job, user)
        entity_logit, h_entity = self.entity_layer(x)
        entity_vec = torch.sigmoid(entity_logit)
        vec = torch.stack([text_vec, entity_vec])
        vec = vec.permute(1, 0, 2)
        vec_att = self.atten_layer(vec)
        base_prob = self.mlp(vec_att)

        inter = torch.cat([h_text, h_entity, h_text - h_entity, h_text * h_entity], dim=1)
        inter_prob = torch.sigmoid(self.fuse_head(inter))  # [B,1]

        g = torch.sigmoid(self.gate)
        out = g * inter_prob + (1 - g) * base_prob
        return out.squeeze(1), text_logit

def training(n_epoch, lr, train, valid, model, device, model_name, model_dir="./"):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nstart training, total parameter:{}, trainable:{}\n".format(total, trainable))
    model.to(device)
    model.train()
    criterion = nn.BCELoss()
    t_batch = len(train)
    v_batch = len(valid)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epoch, eta_min=0, last_epoch=-1)
    best_acc, best_precision, best_recall, best_f1, best_auc = 0, 0, 0, 0, 0
    aux_weight = getattr(model, 'aux_loss_weight', 0.2)

    for epoch in range(n_epoch):
        start_time = time.time()
        total_loss, total_acc = 0, 0
        pred_label = []
        pred_score = []
        y_label = []
        # training
        for i, (jobs, users, entities, labels) in enumerate(train):
            jobs = jobs.to(torch.float32)
            jobs = jobs.to(device)

            users = users.to(torch.float32)
            users = users.to(device)

            entities = entities.to(torch.float32)
            entities = entities.to(device)

            labels = labels.to(torch.float32)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs, text_logit = model(jobs, users, entities)
            loss = criterion(outputs, labels) + aux_weight * criterion(torch.sigmoid(text_logit.squeeze(-1)), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()
            batch_scores = list(outputs.cpu().detach().numpy())
            pred_score.extend(batch_scores)
            pred_label.extend([0 if p < 0.5 else 1 for p in batch_scores])
            y_label.extend(list(labels.cpu().detach().numpy()))
        train_losses = total_loss/t_batch
        train_acc = accuracy_score(y_label, pred_label)
        train_precision = precision_score(y_label, pred_label)
        train_recall = recall_score(y_label, pred_label)
        train_auc = roc_auc_score(y_label, pred_score)
        train_f1 = f1_score(y_label, pred_label)
        print('[ Epoch{}: {}/{}] '.format(epoch+1, i+1, t_batch))
        print('\nTrain | Loss:{:.5f} ACC:{:.5f} Precision:{:.5f} Recall:{:.5f} AUC:{:.5f} F1:{:.5f} Time:{:.6f}'.format(train_losses,train_acc,train_precision, train_recall,train_auc,train_f1, time.time()-start_time))

        # evaluation
        model.eval()
        with torch.no_grad():
            pred_score = []
            pred_label = []
            y_label = []
            total_loss, total_acc = 0, 0
            for i, (jobs, users, entities, labels) in enumerate(valid):
                jobs = jobs.to(torch.float32)
                jobs = jobs.to(device)

                users = users.to(torch.float32)
                users = users.to(device)

                entities = entities.to(torch.float32)
                entities = entities.to(device)

                labels = labels.to(torch.float32)
                labels = labels.to(device)

                outputs, _ = model(jobs, users, entities)

                loss = criterion(outputs, labels)
                total_loss += loss.item()
                batch_scores = list(outputs.cpu().detach().numpy())
                pred_score.extend(batch_scores)
                pred_label.extend([0 if p < 0.5 else 1 for p in batch_scores])
                y_label.extend(list(labels.cpu().detach().numpy()))
            val_losses = total_loss/v_batch
            val_acc = accuracy_score(y_label, pred_label)
            val_precision = precision_score(y_label, pred_label)
            val_recall = recall_score(y_label, pred_label)
            val_auc = roc_auc_score(y_label, pred_score)
            val_f1 = f1_score(y_label, pred_label)
            print('\nVal | Loss:{:.5f} ACC:{:.5f} Precision:{:.5f} Recall:{:.5f} AUC:{:.5f} F1:{:.5f} Time:{:.6f}'.format(val_losses,val_acc,val_precision, val_recall,val_auc,val_f1, time.time()-start_time))

            if val_acc > best_acc:
                best_acc = val_acc
                best_precision = val_precision
                best_recall = val_recall
                best_f1 = val_f1
                best_auc = val_auc
                torch.save(model, "{}/{}.model".format(model_dir, model_name))
                print('save model with acc: {:.3f}, recall: {:.3f}, auc: {:.3f}'.format(best_acc,best_recall,best_auc))
        print('------------------------------------------------------')
        lr_scheduler.step()
        model.train()
    return best_acc, best_precision, best_recall, best_f1, best_auc

def testing(model, test_loader):
    pred_label = []
    pred_score = []
    y_label = []
    model.eval()
    with torch.no_grad():
        for i, (jobs, users, entities, labels) in enumerate(test_loader):
            jobs = jobs.to(torch.float32)
            jobs = jobs.to(device)

            users = users.to(torch.float32)
            users = users.to(device)

            entities = entities.to(torch.float32)
            entities = entities.to(device)

            labels = labels.to(torch.float32)
            labels = labels.to(device)

            outputs, _ = model(jobs, users, entities)

            batch_scores = list(outputs.cpu().detach().numpy())
            pred_score.extend(batch_scores)
            pred_label.extend([0 if p < 0.5 else 1 for p in batch_scores])
            y_label.extend(list(labels.cpu().detach().numpy()))

        test_acc = accuracy_score(y_label, pred_label)
        test_precision = precision_score(y_label, pred_label)
        test_recall = recall_score(y_label, pred_label)
        test_auc = roc_auc_score(y_label, pred_score)  # 优化：AUC 用连续输出
        test_f1 = f1_score(y_label, pred_label)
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
    seed_list=[] #set the seeds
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
    w2v_model = word2vec.Word2Vec(text_array,  vector_size=8, window=5, min_count=2, workers=8, epochs=10, sg=1)
    w2v_model.save('word2vec_all.model')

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
    # 设置模型参数
    hidden_units = [128, 64, 32]
    dnn_dropout = 0.2
    lstm_dim = 32
    lstm_hd_size = 128
    num_lstm_layers = 1
    dropout = 0.2
    vec_size_2 = 32

    # 训练参数
    epoch = 20
    lr = 0.001
    batch_size = 32
    model_dir = 'APJFMF'  # change with your model save path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = torch.load("train_4.dataset")
    val_dataset = torch.load("val_4.dataset")
    test_dataset = torch.load("test_4.dataset")
    for _name, _ds in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        assert _ds.job.shape[-1] == lstm_dim and _ds.user.shape[-1] == lstm_dim, (
            f"{_name} 句向量维度与 lstm_dim={lstm_dim} 不一致: "
            f"job={tuple(_ds.job.shape)}, user={tuple(_ds.user.shape)}"
        )

    # dataloader导入
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)  # 优化：验证集不打乱
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)  # 优化：测试集不打乱

    # train_dataset, test_dataset, val_dataset = train_test_val_split(dataset, 0.6, 0.2, 0.2)
    test_acc_list, test_precision_list, test_recall_list, test_f1_list, test_auc_list = [], [], [], [], []
    train_acc_list, train_precision_list, train_recall_list, train_f1_list, train_auc_list = [], [], [], [], []
    train_runtime_list, test_runtime_list = [], []
    for seed in seed_list:
        print(f"\n========== 当前种子: {seed} ==========")
        setup_seed(seed)
        model_name = "APJFMF_noSimcse_seed_"+str(seed)

        # 定义模型
        APJFFF_model = APJFMF_connect(lstm_dim, lstm_hd_size, num_lstm_layers, vec_size_2, dropout, feature_columns, hidden_units, dnn_dropout)

        # 进行训练
        start = time.perf_counter()
        best_acc, best_precision, best_recall, best_f1, best_auc = training(epoch, lr, train_loader, val_loader, APJFFF_model, device, model_name, model_dir)

        end = time.perf_counter()
        t = end - start
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        # 输出结果（验证集）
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

        # 输出结果(测试集)
        start = time.perf_counter()
        test_acc, test_auc, test_precision, test_recall, test_f1 = testing(
            torch.load(model_dir+'/'+ model_name +'.model'), test_loader)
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