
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
from sklearn.metrics import roc_auc_score, accuracy_score,recall_score,f1_score
import datetime
from transformers import BertConfig, BertModel, BertTokenizer, BertForMaskedLM
import warnings
import random
from tqdm import tqdm
warnings.filterwarnings('ignore')
from gensim.models import word2vec, Word2Vec

# 设置随机数种子（CUDA/cuDNN 相关调用按当前机器是否具备相应后端决定，CPU 机器上安全跳过）
def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True

# 设置随机数种子
setup_seed(2023)

dataset = pd.read_csv('raw_data.csv',dtype = {'JobID': 'str', 'UserID': 'str'})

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

# 每行技能数不一致（实测 1~42 个），skill_job_emb / skill_user_emb 是 ragged 列表。
# numpy >= 1.24 不允许 np.array/np.concatenate 隐式转成 object 数组，会直接抛
# "setting an array element with a sequence"。Word2Vec 需要的本来就是「词列表的序列」，
# 直接用 Python list 拼接即可，语义与旧的 np.concatenate(axis=0) 完全一致。
text_array = skill_job_emb + skill_user_emb

# gensim 4.x: size -> vector_size, iter -> epochs；gensim 3.x 仍用旧名，这里做兼容
try:
    w2v_model = word2vec.Word2Vec(text_array, vector_size=8, window=5, min_count=2, workers=8, epochs=10, sg=1)
except TypeError:
    w2v_model = word2vec.Word2Vec(text_array, vector_size=8, window=5, min_count=2, workers=8, iter=10, sg=1)
w2v_model.save('word2vec_all.model')

w2v_model = Word2Vec.load('word2vec_all.model')

# gensim 4.x 把 index2word 改名为 index_to_key
word_present_list = list(
    w2v_model.wv.index_to_key if hasattr(w2v_model.wv, 'index_to_key')
    else w2v_model.wv.index2word
)
word_present_set = set(word_present_list)
dataset['skill_job'] = dataset['skill_job'].apply(lambda x: [i for i in x if i in word_present_set])
dataset['skill_user'] = dataset['skill_user'].apply(lambda x: [i for i in x if i in word_present_set])

# 先用列平均值，后面看情况再改
# 注意：min_count=2 会过滤掉低频技能，实测有 8 行 job 会被过滤成空列表。
# np.mean([]) 只会给出 nan 并报警告，后面取 [0] 会抛异常，这里显式用零向量兜底。
def _skills_to_vector(skills):
    if not skills:
        return np.zeros((1, 8))
    return np.mean([np.array(w2v_model.wv[i]).reshape(1, 8) for i in skills], axis=0)

dataset['skill_job'] = dataset['skill_job'].apply(_skills_to_vector)
dataset['skill_user'] = dataset['skill_user'].apply(_skills_to_vector)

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
## TODO userid jobid应该放进去吗
sparse_feas_user = ['UserID','性别','专业']
sparse_feas_job = ['JobID','企业融资阶段','企业人员规模','企业休息时间','企业加班情况','岗位一级类别','岗位三级类别','岗位工作经验','岗位招聘类型'] # '岗位二级类别'
sparse_feas_match = ['match_degree','match_loc_job','match_loc_corp']
sparse_feas = sparse_feas_user + sparse_feas_job + sparse_feas_match

def sparseFeature(feat, feat_num,embed_dim=8):
    # if len(dataset[feat].unique()) < embed_dim:
    #     embed_dim = len(dataset[feat].unique())
    return {'feat':feat, 'feat_num':feat_num, 'embed_dim':embed_dim}

def denseFeature(feat):
    return {'feat':feat}

def vecFeature(feat):
    return{'feat':feat}

embed_dim = 8
feature_columns = [[denseFeature(feat) for feat in dense_feas]] +[[sparseFeature(feat, len(dataset[feat].unique()), embed_dim=embed_dim) for feat in sparse_feas]]

for feat in sparse_feas:
    le = LabelEncoder()
    dataset[feat]=dataset[feat].astype('str')
    dataset[feat] = le.fit_transform(dataset[feat])

mms = MinMaxScaler()
dataset[dense_feas] = mms.fit_transform(dataset[dense_feas])

def train_test_val_split(x1, ratio_train, ratio_test, ratio_val):
    x1_train, x1_middle = train_test_split(x1, test_size=1-ratio_train)
    ratio = ratio_val/(ratio_test + ratio_val)
    x1_test, x1_validation = train_test_split(x1_middle, test_size=ratio)
    return x1_train, x1_test, x1_validation

# 划分训练集、测试集和验证集
train_dataset, test_dataset, val_dataset = train_test_val_split(dataset, 0.6, 0.2, 0.2)

# 划分之后取DeepFM部分用于后续训练
train_dataset_DeepFM = train_dataset[dense_feas + sparse_feas + vec_feas + ['label']]
test_dataset_DeepFM = test_dataset[dense_feas + sparse_feas + vec_feas + ['label']]
val_dataset_DeepFM = val_dataset[dense_feas + sparse_feas + vec_feas + ['label']]

trn_x_DeepFM = train_dataset_DeepFM.drop('label', axis=1).values
trn_y_DeepFM = train_dataset_DeepFM['label'].values

val_x_DeepFM = val_dataset_DeepFM.drop('label', axis=1).values
val_y_DeepFM = val_dataset_DeepFM['label'].values

test_x_DeepFM = test_dataset_DeepFM.drop('label', axis=1).values
test_y_DeepFM = test_dataset_DeepFM['label'].values

# DeepFM 的数值/稀疏特征只是普通张量，不需要放在 GPU 上参与 SimCSE 前向；
# 保存在 CPU 上更通用，后续训练脚本读到后可自行 .to(device)。
train_x = torch.FloatTensor(trn_x_DeepFM)
val_x = torch.FloatTensor(val_x_DeepFM)
test_x = torch.FloatTensor(test_x_DeepFM)

EPOCHS = 1
SAMPLES = 10000
BATCH_SIZE = 64
# SimCSE 推理批大小：多卡时一次前向会被 DataParallel 按 batch 维切分到所有 GPU，
# 批越大越能喂满每张卡；显存不足时调小（如 128）。
INFER_BATCH_SIZE = 256
LR = 1e-5
DROPOUT = 0.3
MAXLEN = 64
POOLING = 'cls'  # choose in ['cls', 'pooler', 'first-last-avg', 'last-avg']
# 唯一的设备出口：统计可见 GPU 数量，有就用 cuda:0，否则回退 cpu。
# 后续所有 .to(...) / torch.load 的 map_location / DataParallel 都引用这些变量。
GPU_COUNT = torch.cuda.device_count()
DEVICE = torch.device('cuda' if GPU_COUNT > 0 else 'cpu')
if GPU_COUNT > 1:
    names = [torch.cuda.get_device_name(i) for i in range(GPU_COUNT)]
    print(f'[设备] 检测到 {GPU_COUNT} 块 GPU: {names}；将启用多卡并行（DataParallel）')
else:
    print(f'[设备] 检测到 {GPU_COUNT} 块 GPU；DEVICE = {DEVICE}')

model_path = '../SimCSE/BERT/bert_wwm_ext_chinese_pytorch'
SAVE_PATH = '../SimCSE/simcse.pt'
tokenizer = BertTokenizer.from_pretrained(model_path)

def job_embedding(datasets):
    job_emb = []
    for descriptions in datasets['岗位描述'].values:
        description = re.split(r'[：；。！？]', descriptions.replace('\n', ''))
        # print(len(description))
        if len(description) > 10:
            description = description[:10]
        else:
            pad_length = 10 - len(description)
            for i in range(pad_length):
                description.append('')
        job_emb.append(description)
    return job_emb


# 经验部分padding 1864828
def user_embedding(datasets):
    user_emb = []
    for experiences in datasets.experience.values:
        experience = re.split(r'[：；。！？]', experiences.replace('\n', ''))
        if len(experience) > 10:
            experience = experience[:10]
        else:
            pad_length = 10 - len(experience)
            for i in range(pad_length):
                experience.append('')
        user_emb.append(experience)
    return user_emb

train_job = job_embedding(train_dataset)
train_user = user_embedding(train_dataset)

test_job = job_embedding(test_dataset)
test_user = user_embedding(test_dataset)

val_job = job_embedding(val_dataset)
val_user = user_embedding(val_dataset)

class JobUserDataset(data.Dataset):
    '''
    Expected data shape like:(data_num, data_len)
    '''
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
        config.attention_probs_dropout_prob = DROPOUT  # 修改config的dropout系数
        config.hidden_dropout_prob = DROPOUT
        self.bert = BertModel.from_pretrained(pretrained_model, config=config)
        self.pooling = pooling

    def forward(self, input_ids, attention_mask, token_type_ids):
        #last_hidden_state, pooler_output, hidden_states = self.bert(input_ids, attention_mask, token_type_ids, output_hidden_states=True)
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

# simCSE预测向量表示
def predict(model,text):
    model.eval()
    with torch.no_grad():
        # .to(DEVICE) 无 GPU 时是 no-op，有 GPU 时自动搬到显卡，无需改动
        text_input_ids = text.get('input_ids').squeeze(1).to(DEVICE)
        text_attention_mask = text.get('attention_mask').squeeze(1).to(DEVICE)
        text_token_type_ids = text.get('token_type_ids').squeeze(1).to(DEVICE)
        text_pred = model(text_input_ids, text_attention_mask, text_token_type_ids)
    return text_pred

# text转id
def text_2_id(text):
    return tokenizer(text, max_length=MAXLEN, truncation=True, padding='max_length', return_tensors='pt')

# simCSE 模型定义
assert POOLING in ['cls', 'pooler', 'last-avg', 'first-last-avg']
simcse_model = SimcseModel(pretrained_model=model_path, pooling=POOLING)
# 关键：map_location 必须指定。若权重是在 GPU 上保存的，纯 CPU 机器上
# 不带 map_location 的 torch.load 会报 "Attempting to deserialize object on a CUDA device"。
# 统一映射到 DEVICE：有 GPU 加载到显卡，无 GPU 自动加载到内存。
state_dict = torch.load(SAVE_PATH, map_location=DEVICE)

# transformers 版本差异（以 bert.embeddings.position_ids 为代表）：
#   旧版：该 buffer 是 persistent=True  -> 存进 state_dict，模型加载时期望它
#   新版(本机 4.48.3)：persistent=False -> 不进 state_dict，checkpoint 里就成了多余键
# 因此不能固定地"删除"或"保留"，而要以当前模型期望的键集合为准做双向对齐：
#   checkpoint 多出的键 -> 丢弃；模型期望但 checkpoint 缺失的键 -> 用模型当前值补齐。
model_keys = set(simcse_model.state_dict().keys())
ckpt_keys = set(state_dict.keys())
unexpected = ckpt_keys - model_keys   # checkpoint 有、模型不要
missing = model_keys - ckpt_keys      # 模型要、checkpoint 没有

if unexpected or missing:
    print(f'[权重兼容] 丢弃多余键: {sorted(unexpected)}；补齐缺失键: {sorted(missing)}')
    for k in unexpected:
        state_dict.pop(k, None)
    if missing:
        model_state = simcse_model.state_dict()
        for k in missing:
            # position_ids 一类是非持久 buffer / 固定常量，用模型自带值填充即可
            state_dict[k] = model_state[k]

simcse_model.load_state_dict(state_dict)
# 先放到设备，再按可见 GPU 数决定是否包装 DataParallel。
# 注意顺序：必须在 load_state_dict 之后包装，否则权重键会带 module. 前缀导致加载失败。
simcse_model = simcse_model.to(DEVICE)
if GPU_COUNT > 1:
    simcse_model = nn.DataParallel(simcse_model, device_ids=list(range(GPU_COUNT)), output_device=0)
    print(f'[多GPU] 已用 DataParallel 包装，参与推理的 GPU: {list(range(GPU_COUNT))}')
print('读取simcse模型成功')
# 分别转tensor
def txt2tensor(texts, desc='编码'):
     # 关键：把「逐句推理」改成「批量推理」，DataParallel 才能按 batch 维把
     # 一个大批次切分到多张 GPU 上并行计算（逐句 batch=1 时多卡起不到作用）。
     #
     # 先把所有样本的所有句子展平，按 INFER_BATCH_SIZE 分批过模型，再 reshape 回去。
     # 每个样本固定 10 句（job_embedding/user_embedding 已 padding 到 10）。
     N_SENT = 10
     flat = [s for t in texts for s in t]                 # [N*10] 个句子
     vecs = []
     for i in tqdm(range(0, len(flat), INFER_BATCH_SIZE), desc=desc, unit='batch'):
         chunk = flat[i:i + INFER_BATCH_SIZE]
         enc = tokenizer(chunk, max_length=MAXLEN, truncation=True, padding='max_length', return_tensors='pt')
         ids = enc['input_ids'].to(DEVICE)
         mask = enc['attention_mask'].to(DEVICE)
         tt = enc['token_type_ids'].to(DEVICE)
         with torch.no_grad():
             out = simcse_model(ids, mask, tt)            # 输出 [batch, hidden]
         vecs.append(out.cpu())
     all_vec = torch.cat(vecs, dim=0)                     # [N*10, hidden]
     tensor3d = all_vec.view(len(texts), N_SENT, -1)      # [N, 10, hidden]，与原逻辑一致
     # 结果统一放回 CPU 保存：.dataset 文件与设备无关，任何机器都能直接 torch.load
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

train_dataset = JobUserDataset(train_job_tensor, train_user_tensor, train_x, train_y_tensor)
val_dataset = JobUserDataset(val_job_tensor, val_user_tensor, val_x, val_y_tensor)
test_dataset = JobUserDataset(test_job_tensor, test_user_tensor, test_x, test_y_tensor)

#save datasets
torch.save(train_dataset, "train.dataset")
torch.save(val_dataset, "val.dataset")
torch.save(test_dataset, "test.dataset")