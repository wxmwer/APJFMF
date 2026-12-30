import pandas as pd
import re
# import jieba
# from tqdm import tqdm
# from gensim.models import word2vec, Word2Vec
import random
# import time
from typing import Dict, List
import jsonlines
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# from loguru import logger
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertConfig, BertModel, BertTokenizer, BertForMaskedLM
from sklearn.model_selection import train_test_split
# from transformers.tokenization_utils import PreTrainedTokenizer

# 设置随机数种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# 设置随机数种子
setup_seed(2023)

dataset = pd.read_csv('data.csv', dtype={'candidate_id': 'str', 'job_id': 'str'})

_ABBREV = ('e.g.', 'i.e.', 'U.S.', 'U.K.', 'B.Tech', 'B.Sc', 'M.Tech', 'M.Sc',
           'B.A.', 'M.A.', 'Ph.D', 'Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Prof.',
           'Sr.', 'Jr.', 'Inc.', 'Ltd.', 'Co.', 'No.', 'vs.', 'etc.')

def split_sentences(text, min_len=6):
    text = '' if text is None else str(text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    for a in _ABBREV:                       # 保护缩写句点，避免 B.Tech -> B / Tech
        text = re.sub(re.escape(a), a.replace('.', '\x00'), text, flags=re.I)
    blocks = re.split(r'\n+|[•·]|(?<=;)\s+', text)
    sents = []
    for b in blocks:
        for p in re.split(r'(?<=[.!?])\s+', b):
            p = p.strip().replace('\x00', '.')
            if len(p) >= min_len:
                sents.append(p)
    return sents

list_job = []
for descriptions in dataset['job_description'].values:
    list_job.extend(split_sentences(descriptions))

list_user_exp = []
for experiences in dataset['experience_text'].values:
    list_user_exp.extend(split_sentences(experiences))

ist_user_res = []
for resume in dataset['resume_text'].values:
    ist_user_res.extend(split_sentences(resume))
list_all = list_job + list_user_exp + ist_user_res

def train_test_val_split(list,ratio_train,ratio_test,ratio_val):
    train, middle = train_test_split(list, test_size=1-ratio_train, random_state=20)
    ratio = ratio_val/(1-ratio_train)
    test, validation = train_test_split(middle, test_size=ratio, random_state=20)
    return train, test, validation

train_data, test_data, dev_data = train_test_val_split(list_all, 0.6,0.2,0.2)

# simCSE
# 基本参数
EPOCHS = 1
SAMPLES = 10000
BATCH_SIZE = 64
LR = 1e-5
DROPOUT = 0.3
MAXLEN = 64
POOLING = 'cls'  # choose in ['cls', 'pooler', 'first-last-avg', 'last-avg']
VISIBLE_GPUS = [0, 1]  # 参与训练的两张卡；改单卡时改为 [0] 即可
GPU_COUNT = torch.cuda.device_count()
assert GPU_COUNT >= len(VISIBLE_GPUS), f'需要至少 {len(VISIBLE_GPUS)} 张 GPU，当前仅检测到 {GPU_COUNT} 张'
torch.cuda.set_device(VISIBLE_GPUS[0])
DEVICE = torch.device(f'cuda:{VISIBLE_GPUS[0]}')

# 预训练模型目录
model_path = '../SimCSE/BERT/bert-base-cased'
# 微调后参数存放位置
SAVE_PATH = 'simcse.pt'

class TrainDataset(Dataset):

    def __init__(self, data: List):
        self.data = data

    def __len__(self):
        return len(self.data)

    def text_2_id(self, text: str):
        return tokenizer([text, text], max_length=MAXLEN, truncation=True, padding='max_length', return_tensors='pt')

    def __getitem__(self, index: int):
        return self.text_2_id(self.data[index])


class SimcseModel(nn.Module):
    def __init__(self, pretrained_model, pooling):
        super(SimcseModel, self).__init__()
        config = BertConfig.from_pretrained(pretrained_model)
        config.attention_probs_dropout_prob = DROPOUT  # 修改config的dropout系数
        config.hidden_dropout_prob = DROPOUT
        self.bert = BertModel.from_pretrained(pretrained_model, config=config)
        self.pooling = pooling

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(input_ids, attention_mask, token_type_ids, output_hidden_states=True)
        if self.pooling == 'cls':
            return out.last_hidden_state[:, 0]


        if self.pooling == 'pooler':
            return out.pooler_output


        if self.pooling == 'last-avg':
            last = out.last_hidden_state
            return ((last * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(-1).unsqueeze(-1))

        if self.pooling == 'first-last-avg':
            first = out.hidden_states[1]
            last = out.hidden_states[-1]
            pooled_result = ((first + last) / 2.0 * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(
                -1).unsqueeze(-1)
            return pooled_result

# 损失函数
def simcse_unsup_loss(y_pred: 'tensor') -> 'tensor':
    y_true = torch.arange(y_pred.shape[0], device=DEVICE)
    y_true = (y_true - y_true % 2 * 2) + 1
    sim = F.cosine_similarity(y_pred.unsqueeze(1), y_pred.unsqueeze(0), dim=-1)
    sim = sim - torch.eye(y_pred.shape[0], device=DEVICE) * 1e12
    sim = sim / 0.05
    loss = F.cross_entropy(sim, y_true)
    return loss

def eval(model, dataloader) -> float:
    total = 0
    total_correct = 0
    model.eval()
    with torch.no_grad():
        for batch_idx, source in enumerate(tqdm(dataloader), start=1):
            real_batch_num = source.get('input_ids').shape[0]
            input_ids = source.get('input_ids').view(real_batch_num * 2, -1).to(DEVICE)
            attention_mask = source.get('attention_mask').view(real_batch_num * 2, -1).to(DEVICE)
            token_type_ids = source.get('token_type_ids').view(real_batch_num * 2, -1).to(DEVICE)

            pred = model(input_ids, attention_mask, token_type_ids)
            labels = torch.arange(pred.shape[0], device=DEVICE)
            pred = torch.argmax(pred, dim=1)
            correct = (labels == pred).sum()
            total_correct += correct
            total += pred.size(0)
    acc = total_correct/total
    return acc


def train(model, train_dl, dev_dl, optimizer) -> None:
    """模型训练函数"""
    model.train()
    global best
    for batch_idx, source in enumerate(tqdm(train_dl), start=1):
        real_batch_num = source.get('input_ids').shape[0]
        input_ids = source.get('input_ids').view(real_batch_num * 2, -1).to(DEVICE)
        attention_mask = source.get('attention_mask').view(real_batch_num * 2, -1).to(DEVICE)
        token_type_ids = source.get('token_type_ids').view(real_batch_num * 2, -1).to(DEVICE)

        out = model(input_ids, attention_mask, token_type_ids)
        loss = simcse_unsup_loss(out)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_idx % 10 == 0:
            print(f'loss: {loss.item():.4f}')
            corrcoef = eval(model, dev_dl)
            model.train()
            if best < corrcoef:
                best = corrcoef
                raw_model = model.module if isinstance(model, nn.DataParallel) else model
                torch.save(raw_model.state_dict(), SAVE_PATH)
                print(f"higher corrcoef: {best:.4f} in batch: {batch_idx}, save model")


print(f'device: {DEVICE}, pooling: {POOLING}, model path: {model_path}')
tokenizer = BertTokenizer.from_pretrained(model_path)


train_dataloader = DataLoader(TrainDataset(train_data), batch_size=BATCH_SIZE, drop_last = True)
dev_dataloader = DataLoader(TrainDataset(dev_data), batch_size=BATCH_SIZE, drop_last = True)
test_dataloader = DataLoader(TrainDataset(test_data), batch_size=BATCH_SIZE, drop_last = True)

# 定义模型
assert POOLING in ['cls', 'pooler', 'last-avg', 'first-last-avg']
model = SimcseModel(pretrained_model=model_path, pooling=POOLING).to(DEVICE)
if GPU_COUNT > 1:
    names = [torch.cuda.get_device_name(i) for i in VISIBLE_GPUS]
    print(f'[双卡并行] 参与训练的 GPU: {VISIBLE_GPUS} {names}；主卡 output_device={VISIBLE_GPUS[0]}')
    model = nn.DataParallel(model, device_ids=VISIBLE_GPUS, output_device=VISIBLE_GPUS[0])
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# 模型训练
best = 0
for epoch in range(EPOCHS):
    train(model, train_dataloader, dev_dataloader, optimizer)

# 模型测试：加载无 module. 前缀的纯权重回原始模块（DataParallel 下需访问 model.module）
raw_model = model.module if isinstance(model, nn.DataParallel) else model
raw_model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
dev_corrcoef = eval(model, dev_dataloader)
test_corrcoef = eval(model, test_dataloader)

