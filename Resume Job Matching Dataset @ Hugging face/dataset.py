import argparse
import json
import os
import random
import re
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from torch.utils import data
from tqdm import tqdm
from transformers import BertConfig, BertModel, BertTokenizer
from gensim.models import word2vec, Word2Vec

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(BASE_DIR)
SPLIT_SEED = 2023
N_SENT = 10


def _resolve_bert_path(custom=None):
    if custom:
        return custom if os.path.isabs(custom) else os.path.join(BASE_DIR, custom)
    candidates = [
        os.path.join(CODE_DIR, 'SimCSE', 'BERT', 'bert-base-cased'),
    ]
    for p in candidates:
        if os.path.isfile(os.path.join(p, 'config.json')) or os.path.isfile(os.path.join(p, 'bert_config.json')):
            return p
    return candidates[0]

def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True


def _patch_numpy_randomstate_ctor():
    try:
        import inspect
        import numpy.random._pickle as np_pickle

        ctor = getattr(np_pickle, '__randomstate_ctor', None)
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

        def _compat_ctor(*args, **kwargs):
            return np.random.RandomState()

        np_pickle.__randomstate_ctor = _compat_ctor
        print('[compat] 已修补 numpy.random._pickle.__randomstate_ctor')
    except Exception as e:
        print('[compat] 跳过 numpy RandomState 修补:', e)


def load_word2vec(w2v_path):
    _patch_numpy_randomstate_ctor()
    try:
        return Word2Vec.load(w2v_path)
    except TypeError as e:
        if 'randomstate_ctor' in str(e).lower():
            import numpy.random._pickle as _np_pickle
            _np_pickle.__randomstate_ctor = lambda *a, **k: np.random.RandomState()
            return Word2Vec.load(w2v_path)
        raise


def parse_skills(raw):
    if raw is None:
        return []
    s = str(raw).strip()
    if not s or s.lower() == 'nan':
        return []
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return [str(x).strip().lower().replace(' ', '_') for x in v if str(x).strip()]
    except (ValueError, TypeError):
        pass
    return [str(x).strip().lower().replace(' ', '_')
            for x in re.split(r'[,;]', s) if str(x).strip()]


# 英文分句标点，并保护常见缩写中的句点；口径与同文件夹 simcse_train.py 一致
_ABBREV = ('e.g.', 'i.e.', 'U.S.', 'U.K.', 'B.Tech', 'B.Sc', 'M.Tech', 'M.Sc',
           'B.A.', 'M.A.', 'Ph.D', 'Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Prof.',
           'Sr.', 'Jr.', 'Inc.', 'Ltd.', 'Co.', 'No.', 'vs.', 'etc.')


def split_sentences(text, min_len=6):
    text = '' if text is None else str(text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    for a in _ABBREV:
        text = re.sub(re.escape(a), a.replace('.', '\x00'), text, flags=re.I)
    blocks = re.split(r'\n+|[•·]|(?<=;)\s+', text)
    sents = []
    for b in blocks:
        for p in re.split(r'(?<=[.!?])\s+', b):
            p = p.strip().replace('\x00', '.')
            if len(p) >= min_len:
                sents.append(p)
    return sents


def train_test_val_split(x1, ratio_train, ratio_test, ratio_val, seed=SPLIT_SEED):
    x1_train, x1_middle = train_test_split(x1, test_size=1 - ratio_train, random_state=seed)
    ratio = ratio_val / (ratio_test + ratio_val)
    x1_test, x1_validation = train_test_split(x1_middle, test_size=ratio, random_state=seed)
    return x1_train, x1_test, x1_validation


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


class SimcseModel(nn.Module):
    """Simcse无监督模型定义"""

    def __init__(self, pretrained_model, pooling):
        super(SimcseModel, self).__init__()
        config = BertConfig.from_pretrained(pretrained_model)
        config.attention_probs_dropout_prob = DROPOUT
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
            return ((first + last) / 2.0 * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(
                -1).unsqueeze(-1)
        raise ValueError('Unknown pooling: {}'.format(self.pooling))


# SimCSE 推理参数（与 simcse_train.py 保持一致：MAXLEN=64, POOLING='cls'）
EPOCHS = 1
SAMPLES = 10000
BATCH_SIZE = 64
INFER_BATCH_SIZE = 256
LR = 1e-5
DROPOUT = 0.3
MAXLEN = 64
POOLING = 'cls'  # choose in ['cls', 'pooler', 'first-last-avg', 'last-avg']


def main():
    parser = argparse.ArgumentParser(description='为新 Resume Job Matching 数据集生成 train/val/test.dataset')
    parser.add_argument('--data', default=os.path.join(BASE_DIR, 'data.csv'), help='输入 CSV 路径')
    parser.add_argument('--w2v-out', default=os.path.join(BASE_DIR, 'word2vec_all.model'), help='Word2Vec 模型保存路径')
    parser.add_argument('--w2v-model', default=None,
                        help='复用已有 Word2Vec 模型路径（不重新训练，D 自动取该模型的 vector_size）')
    parser.add_argument('--w2v-dim', type=int, default=8,
                        help='新建 Word2Vec 的词向量维度 D（默认 8，与原流程兼容；D 维全部进入特征）')
    parser.add_argument('--bert-path', default=None, help='BERT 预训练目录（默认自动匹配英文 bert-base-cased）')
    parser.add_argument('--simcse-ckpt', default=os.path.join(BASE_DIR, 'simcse.pt'), help='SimCSE 权重路径')
    parser.add_argument('--out-dir', default=BASE_DIR, help='.dataset 输出目录')
    parser.add_argument('--max-rows', type=int, default=None, help='仅读取前 N 行（冒烟测试用）')
    args = parser.parse_args()

    setup_seed(2023)

    # ========================================================================
    # 1. 读取新数据集
    # ========================================================================
    dataset = pd.read_csv(args.data, dtype={'candidate_id': 'str', 'job_id': 'str', 'label': 'int'},
                          nrows=args.max_rows)
    print('[数据] 读取:', args.data, '形状:', dataset.shape)

    skill_job_emb = [parse_skills(x) for x in dataset['clean_skills_job'].values]
    skill_user_emb = [parse_skills(x) for x in dataset['clean_skills_candidate'].values]

    text_array = skill_job_emb + skill_user_emb

    if args.w2v_model:
        w2v_model = load_word2vec(args.w2v_model)
        vec_dim = int(w2v_model.vector_size)
        print('[Word2Vec] 复用已有模型:', args.w2v_model, '| vector_size =', vec_dim)
    else:
        vec_dim = args.w2v_dim
        if vec_dim <= 0:
            raise ValueError('--w2v-dim 必须为正整数')
        try:
            w2v_model = word2vec.Word2Vec(text_array, vector_size=vec_dim, window=5,
                                          min_count=2, workers=8, epochs=10, sg=1)
        except TypeError:
            w2v_model = word2vec.Word2Vec(text_array, vector_size=vec_dim, window=5,
                                          min_count=2, workers=8, iter=10, sg=1)
        w2v_model.save(args.w2v_out)
        w2v_model = load_word2vec(args.w2v_out)
        print('[Word2Vec] 新训练模型:', args.w2v_out, '| vector_size =', vec_dim)

    word_present_list = list(
        w2v_model.wv.index_to_key if hasattr(w2v_model.wv, 'index_to_key')
        else w2v_model.wv.index2word
    )
    word_present_set = set(word_present_list)
    skill_job_emb = [[i for i in x if i in word_present_set] for x in skill_job_emb]
    skill_user_emb = [[i for i in x if i in word_present_set] for x in skill_user_emb]

    def _skills_to_vector(skills):
        if not skills:
            return np.zeros(vec_dim, dtype=np.float32)
        return np.mean([np.asarray(w2v_model.wv[i], dtype=np.float32).reshape(vec_dim)
                        for i in skills], axis=0)

    job_vecs = [_skills_to_vector(x) for x in skill_job_emb]
    user_vecs = [_skills_to_vector(x) for x in skill_user_emb]
    for i in range(vec_dim):
        dataset['skill_job_' + str(i + 1)] = [float(v[i]) for v in job_vecs]
        dataset['skill_user_' + str(i + 1)] = [float(v[i]) for v in user_vecs]

    dense_feas = ['years_experience', 'years_required']

    text_feas = ['job_title', 'job_description', 'experience_text']

    vec_feas = ['skill_job_' + str(i + 1) for i in range(vec_dim)] + \
               ['skill_user_' + str(i + 1) for i in range(vec_dim)]

    sparse_feas_user = ['candidate_id', 'inferred_category', 'target_position']
    sparse_feas_job = ['job_id', 'category', 'job_title']
    sparse_feas_match = []
    sparse_feas = ['candidate_id', 'job_id', 'inferred_category',
                   'target_position', 'category', 'job_title']

    def sparseFeature(feat, feat_num, embed_dim=8):
        return {'feat': feat, 'feat_num': feat_num, 'embed_dim': embed_dim}

    def denseFeature(feat):
        return {'feat': feat}

    def vecFeature(feat):
        return {'feat': feat}

    embed_dim = 8
    feature_columns = [[denseFeature(feat) for feat in dense_feas]] + \
                      [[sparseFeature(feat, len(dataset[feat].unique()), embed_dim=embed_dim)
                        for feat in sparse_feas]]

    for feat in sparse_feas:
        le = LabelEncoder()
        dataset[feat] = dataset[feat].astype('str')
        dataset[feat] = le.fit_transform(dataset[feat])

    dataset[dense_feas] = dataset[dense_feas].fillna(0).astype('float64')
    mms = MinMaxScaler()
    dataset[dense_feas] = mms.fit_transform(dataset[dense_feas])

    train_dataset, test_dataset, val_dataset = train_test_val_split(dataset, 0.6, 0.2, 0.2)
    print('[划分] train/val/test =', len(train_dataset), len(val_dataset), len(test_dataset),
          '| split_seed =', SPLIT_SEED)

    train_dataset_DeepFM = train_dataset[dense_feas + sparse_feas + vec_feas + ['label']]
    test_dataset_DeepFM = test_dataset[dense_feas + sparse_feas + vec_feas + ['label']]
    val_dataset_DeepFM = val_dataset[dense_feas + sparse_feas + vec_feas + ['label']]

    trn_x_DeepFM = train_dataset_DeepFM.drop('label', axis=1).values
    trn_y_DeepFM = train_dataset_DeepFM['label'].values
    val_x_DeepFM = val_dataset_DeepFM.drop('label', axis=1).values
    val_y_DeepFM = val_dataset_DeepFM['label'].values
    test_x_DeepFM = test_dataset_DeepFM.drop('label', axis=1).values
    test_y_DeepFM = test_dataset_DeepFM['label'].values

    # DeepFM 张量保存在 CPU，后续训练脚本自行 .to(device)
    train_x = torch.FloatTensor(trn_x_DeepFM)
    val_x = torch.FloatTensor(val_x_DeepFM)
    test_x = torch.FloatTensor(test_x_DeepFM)
    print('[DeepFM] 维度:', train_x.shape[1], '= dense', len(dense_feas),
          '+ sparse', len(sparse_feas), '+ vec', len(vec_feas))

    GPU_COUNT = torch.cuda.device_count()
    DEVICE = torch.device('cuda' if GPU_COUNT > 0 else 'cpu')
    if GPU_COUNT > 1:
        names = [torch.cuda.get_device_name(i) for i in range(GPU_COUNT)]
        print('[设备] 检测到 {} 块 GPU: {}；将启用多卡并行（DataParallel）'.format(GPU_COUNT, names))
    else:
        print('[设备] 检测到 {} 块 GPU；DEVICE = {}'.format(GPU_COUNT, DEVICE))

    model_path = _resolve_bert_path(args.bert_path)
    SAVE_PATH = args.simcse_ckpt
    print('[SimCSE] BERT:', model_path, '| 权重:', SAVE_PATH)
    tokenizer = BertTokenizer.from_pretrained(model_path)

    def job_embedding(datasets):
        job_emb = []
        for descriptions in datasets['job_description'].values:
            description = split_sentences(descriptions)
            description = (description + [''] * N_SENT)[:N_SENT]
            job_emb.append(description)
        return job_emb

    def user_embedding(datasets):
        user_emb = []
        for experiences in datasets['experience_text'].values:
            experience = split_sentences(experiences)
            experience = (experience + [''] * N_SENT)[:N_SENT]
            user_emb.append(experience)
        return user_emb

    train_job = job_embedding(train_dataset)
    train_user = user_embedding(train_dataset)
    test_job = job_embedding(test_dataset)
    test_user = user_embedding(test_dataset)
    val_job = job_embedding(val_dataset)
    val_user = user_embedding(val_dataset)

    assert POOLING in ['cls', 'pooler', 'last-avg', 'first-last-avg']
    simcse_model = SimcseModel(pretrained_model=model_path, pooling=POOLING)
    state_dict = torch.load(SAVE_PATH, map_location=DEVICE)

    model_keys = set(simcse_model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    unexpected = ckpt_keys - model_keys
    missing = model_keys - ckpt_keys
    if unexpected or missing:
        print('[权重兼容] 丢弃多余键: {}；补齐缺失键: {}'.format(sorted(unexpected), sorted(missing)))
        for k in unexpected:
            state_dict.pop(k, None)
        if missing:
            model_state = simcse_model.state_dict()
            for k in missing:
                state_dict[k] = model_state[k]

    simcse_model.load_state_dict(state_dict)
    simcse_model = simcse_model.to(DEVICE)
    if GPU_COUNT > 1:
        simcse_model = nn.DataParallel(simcse_model, device_ids=list(range(GPU_COUNT)), output_device=0)
        print('[多GPU] 已用 DataParallel 包装，参与推理的 GPU: {}'.format(list(range(GPU_COUNT))))
    print('读取simcse模型成功')

    def txt2tensor(texts, desc='编码'):
        flat = [s for t in texts for s in t]
        vecs = []
        for i in tqdm(range(0, len(flat), INFER_BATCH_SIZE), desc=desc, unit='batch'):
            chunk = flat[i:i + INFER_BATCH_SIZE]
            enc = tokenizer(chunk, max_length=MAXLEN, truncation=True,
                            padding='max_length', return_tensors='pt')
            ids = enc['input_ids'].to(DEVICE)
            mask = enc['attention_mask'].to(DEVICE)
            tt = enc['token_type_ids'].to(DEVICE)
            with torch.no_grad():
                out = simcse_model(ids, mask, tt)
            vecs.append(out.cpu())
        all_vec = torch.cat(vecs, dim=0)
        tensor3d = all_vec.view(len(texts), N_SENT, -1)
        return tensor3d.cpu()

    train_job_tensor = txt2tensor(train_job, desc='train-岗位')
    train_user_tensor = txt2tensor(train_user, desc='train-用户')
    train_y_tensor = torch.LongTensor(trn_y_DeepFM)

    val_job_tensor = txt2tensor(val_job, desc='val-岗位')
    val_user_tensor = txt2tensor(val_user, desc='val-用户')
    val_y_tensor = torch.LongTensor(val_y_DeepFM)

    test_job_tensor = txt2tensor(test_job, desc='test-岗位')
    test_user_tensor = txt2tensor(test_user, desc='test-用户')
    test_y_tensor = torch.LongTensor(test_y_DeepFM)

    train_ds = JobUserDataset(train_job_tensor, train_user_tensor, train_x, train_y_tensor)
    val_ds = JobUserDataset(val_job_tensor, val_user_tensor, val_x, val_y_tensor)
    test_ds = JobUserDataset(test_job_tensor, test_user_tensor, test_x, test_y_tensor)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(train_ds, os.path.join(args.out_dir, 'train.dataset'))
    torch.save(val_ds, os.path.join(args.out_dir, 'val.dataset'))
    torch.save(test_ds, os.path.join(args.out_dir, 'test.dataset'))
    with open(os.path.join(args.out_dir, 'skill_vec_dim.txt'), 'w', encoding='utf-8') as f:
        f.write(str(vec_dim) + '\n')
    print('[完成] 已保存 train.dataset / val.dataset / test.dataset 到:', args.out_dir,
          '| 技能向量维度 D =', vec_dim)


if __name__ == '__main__':
    main()
