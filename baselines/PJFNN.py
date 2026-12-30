import pandas as pd
import numpy as np

from tqdm import tqdm
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, f1_score, classification_report

import torch
from torch.utils import data
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import jieba.posseg as pseg
import jieba
import random
from gensim.models import word2vec, Word2Vec
from sklearn.model_selection import train_test_split


def pretreatment(comment):

    token_words = jieba.lcut(comment)
    token_words = [w for w in token_words if w not in stop_words]
    token_words =  pseg.cut(' '.join(token_words))
    cleaned_word = []
    for word, tag in token_words:
        if word.isdigit():
            continue
        else:
            cleaned_word.append(word)
    return cleaned_word
def train_word2vec(x):
    model = word2vec.Word2Vec(x, size=200, window=5, min_count=2, workers=8,
                             iter=10, sg=1)
    return model
class Preprocess():
    def __init__(self, sentences, sen_len, w2v_path="./w2v.model"):
        self.w2v_path = w2v_path
        self.sentences = sentences
        self.sen_len = sen_len
        self.idx2word = []
        self.word2idx = {}
        self.embedding_matrix = []

    def get_w2v_model(self):
        self.embedding = Word2Vec.load(self.w2v_path)
        self.embedding_dim = self.embedding.vector_size

    def add_embedding(self, word):
        vector = torch.empty(1, self.embedding_dim)
        torch.nn.init.uniform_(vector)
        self.word2idx[word] = len(self.word2idx)
        self.idx2word.append(word)
        self.embedding_matrix = torch.cat([self.embedding_matrix, vector], 0)

    def make_embedding(self, load=True):
        print("Get embedding ...")
        if load:
            print("loading word2vec model ...")
            self.get_w2v_model()
        else:
            raise NotImplementedError
        for i, word in enumerate(self.embedding.wv.index_to_key):
            self.word2idx[word] = len(self.word2idx)
            self.idx2word.append(word)
            self.embedding_matrix.append(self.embedding.wv[word])
        self.embedding_matrix = torch.tensor(np.array(self.embedding_matrix))
        self.add_embedding("")
        self.add_embedding("")
        print("total words: {}".format(len(self.embedding_matrix)))
        return self.embedding_matrix

    def pad_sentence(self, sentence):
        if len(sentence) > self.sen_len:
            sentence = sentence[:self.sen_len]
        else:
            pad_len = self.sen_len - len(sentence)
            for _ in range(pad_len):
                sentence.append(self.word2idx[''])
        assert len(sentence) == self.sen_len
        return sentence

    def sentence_word2idx(self):
        sentence_list = []
        for i, sen in enumerate(self.sentences):
            sentence_idx = []
            for word in sen:
                if (word in self.word2idx.keys()):
                    sentence_idx.append(self.word2idx[word])
                else:
                    sentence_idx.append(self.word2idx[''])
            sentence_idx = self.pad_sentence(sentence_idx)
            sentence_list.append(sentence_idx)
        return torch.LongTensor(sentence_list)

    def labels_to_tensor(self, y):
        return torch.LongTensor(y)

# TextCNN
class TextCNN(nn.Module):
    def __init__(self, channels, kernel_size, pool_size, dim, method='max'):
        super(TextCNN, self).__init__()
        self.net1 = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size[0]),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.MaxPool2d(pool_size)
        )
        self.net2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size[1]),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((1, dim))
        )
        if method == 'max':
            self.pool = nn.AdaptiveMaxPool2d((1, dim))
        elif method == 'mean':
            self.pool = nn.AdaptiveAvgPool2d((1, dim))
        else:
            raise ValueError('method {} not exist'.format(method))

    def forward(self, x):
        x = self.net1(x)
        x = self.net2(x).squeeze(2)
        x = self.pool(x).squeeze(1)
        return x

# MLP
class MLP(nn.Module):
    def __init__(self, input_size, output_size, dropout):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_size, input_size),
            nn.ReLU(),
            nn.Linear(input_size, output_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.net(x)
        return x

class PJFNN(nn.Module):
    def __init__(self, embedding1,embedding2, channels=1, dropout=0.5, fix_embedding=True):
        super(PJFNN, self).__init__()
        self.dim1 = embedding1.size(1)
        self.dim2 = embedding2.size(1)
        self.channels = channels
        self.embedding1 = nn.Embedding(embedding1.size(0), embedding1.size(1))
        self.embedding1.weight = nn.Parameter(embedding1)
        self.embedding1.weight.requires_grad = False if fix_embedding else True
        # user
        self.embedding2 = nn.Embedding(embedding2.size(0), embedding2.size(1))
        self.embedding2.weight = nn.Parameter(embedding2)
        self.embedding2.weight.requires_grad = False if fix_embedding else True

        self.linear_transform = nn.Linear(200, 64)

        self.geek_layer = TextCNN(
            channels=self.channels,
            kernel_size=[(5, 1), (5, 1)],
            pool_size=(2, 1),
            dim=200,
            method='max'
        )

        self.job_layer = TextCNN(
            channels=self.channels,
            kernel_size=[(5, 1), (5, 1)],
            pool_size=(2, 1),
            dim=200,
            method='mean'
        )

        self.mlp = MLP(
            input_size=128,
            output_size=1,
            dropout=dropout
        )


    def forward(self, job, user):
        job = self.embedding1(job.long())
        job = job.unsqueeze(1)
        job = self.job_layer(job)
        user = self.embedding2(user.long())
        user = user.unsqueeze(1)
        user = self.geek_layer(user)
        user = self.linear_transform(user)
        job = self.linear_transform(job)
        x = torch.cat((user,job),dim=1)
        x = self.mlp(x).squeeze(1)
        return x

'''
制作dataset
'''

class JobUserDataset(data.Dataset):
    def __init__(self, job, user, label):
        self.job = job
        self.user = user
        self.label = label

    def __getitem__(self, idx):
        if self.label is None:
            return self.job[idx], self.user[idx]
        return self.job[idx], self.user[idx], self.label[idx]

    def __len__(self):
        return len(self.job)
def train_test_val_split(x1,x2,y, ratio_train, ratio_test, ratio_val):
    x1_train, x1_middle,x2_train, x2_middle,y_train, y_middle = train_test_split(x1,x2,y, test_size=1-ratio_train)
    ratio = ratio_val/(ratio_test + ratio_val)
    x1_test, x1_validation,x2_test, x2_validation,y_test, y_validation = train_test_split(x1_middle,x2_middle,y_middle, test_size=ratio)
    return x1_train, x1_test, x1_validation,x2_train, x2_test, x2_validation,y_train, y_test, y_validation

def training(n_epoch, lr, train, valid, model, device, model_name, model_dir="./"):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nstart training, total parameter:{}, trainable:{}\n".format(total, trainable))
    model.to(device)
    model.train()
    criterion = nn.BCELoss()
    t_batch = len(train)
    v_batch = len(valid)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_acc, best_precision, best_recall, best_f1, best_auc = 0, 0, 0, 0, 0

    for epoch in range(n_epoch):
        start_time = time.time()
        total_loss, total_acc = 0, 0
        pred_label = []
        y_label = []
        # training
        for i, (jobs, users, labels) in enumerate(train):
            jobs = jobs.to(torch.float32)
            jobs = jobs.to(device)

            users = users.to(torch.float32)
            users = users.to(device)

            # entities = entities.to(torch.float32)
            # entities = entities.to(device)

            labels = labels.to(torch.float32)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(jobs, users)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pred_label.extend([0 if i<0.5 else 1 for i in list(outputs.cpu().detach().numpy())])
            y_label.extend(list(labels.cpu().detach().numpy()))
        train_losses = total_loss/t_batch
        train_acc = accuracy_score(y_label, pred_label)
        train_precision = precision_score(y_label, pred_label)
        train_recall = recall_score(y_label, pred_label)
        train_auc = roc_auc_score(y_label, pred_label)
        train_f1 = f1_score(y_label, pred_label)
        print('[ Epoch{}: {}/{}] '.format(epoch+1, i+1, t_batch))
        print('\nTrain | Loss:{:.5f} ACC:{:.5f} Precision:{:.5f} Recall:{:.5f} AUC:{:.5f} F1:{:.5f} Time:{:.6f}'.format(train_losses,train_acc,train_precision, train_recall,train_auc,train_f1, time.time()-start_time))

        # evaluation
        model.eval()
        with torch.no_grad():
            pred_label = []
            y_label = []
            total_loss, total_acc = 0, 0
            for i, (jobs, users, labels) in enumerate(valid):
                jobs = jobs.to(torch.float32)
                jobs = jobs.to(device)

                users = users.to(torch.float32)
                users = users.to(device)

                # entities = entities.to(torch.float32)
                # entities = entities.to(device)

                labels = labels.to(torch.float32)
                labels = labels.to(device)

                outputs = model(jobs, users)

                loss = criterion(outputs, labels)
                total_loss += loss.item()
                pred_label.extend([0 if i < 0.5 else 1 for i in list(outputs.cpu().detach().numpy())])
                y_label.extend(list(labels.cpu().detach().numpy()))
            val_losses = total_loss/v_batch
            val_acc = accuracy_score(y_label, pred_label)
            val_precision = precision_score(y_label, pred_label)
            val_recall = recall_score(y_label, pred_label)
            val_auc = roc_auc_score(y_label, pred_label)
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
        model.train()
    return best_acc, best_precision, best_recall, best_f1, best_auc
def testing(model, test_loader):
    pred_label = []
    y_label = []
    model.eval()
    with torch.no_grad():
        for i, (jobs, users, labels) in enumerate(test_loader):
            jobs = jobs.to(torch.float32)
            jobs = jobs.to(device)

            users = users.to(torch.float32)
            users = users.to(device)

            # entities = entities.to(torch.float32)
            # entities = entities.to(device)

            labels = labels.to(torch.float32)
            labels = labels.to(device)

            outputs = model(jobs, users)

            pred_label.extend([0 if i < 0.5 else 1 for i in list(outputs.cpu().detach().numpy())])
            y_label.extend(list(labels.cpu().detach().numpy()))

        test_acc = accuracy_score(y_label, pred_label)
        test_precision = precision_score(y_label, pred_label)
        test_recall = recall_score(y_label, pred_label)
        test_auc = roc_auc_score(y_label, pred_label)
        test_f1 = f1_score(y_label, pred_label)
    return test_acc, test_auc, test_precision, test_recall, test_f1

def set_all_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_results_to_txt(seed_list, test_acc_list, test_precision_list,
                         test_recall_list, test_f1_list, test_auc_list,
                         runtime_list, txt_path, state):
    lines = []
    if state=='train':
        lines.append("============= 这是训练集的结果 ==============")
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
    seed_list=[]
    dataset = pd.read_csv('../dataset/raw_data.csv')
    stop_words = [line.strip() for line in open('stopwords/chinese_stopword.txt',encoding='UTF-8').readlines()]
    segment_job =[]
    for content in tqdm(dataset["岗位描述"].values):
        segment_job.append(list(jieba.cut(content)))
    dataset["text_job"] = segment_job
    segment_user = []
    for content in tqdm(dataset["experience"].values):
        segment_user.append(list(jieba.cut(content)))
    dataset["text_user"] = segment_user

    w2v_model_1 = train_word2vec(dataset.text_job.values)
    w2v_model_1.save('./word2vec1.model')
    w2v_model_1 = Word2Vec.load('word2vec_model/word2vec1.model')

    w2v_model_2 = train_word2vec(dataset.text_user.values)
    w2v_model_2.save('./word2vec2.model')
    w2v_model_2 = Word2Vec.load('word2vec_model/word2vec2.model')
    text = []
    for i in dataset['text_job']:
        temp = str(i[1:-1]).split(',')
        text.append([t.strip()[1:-1] for t in temp])
    dataset['text_job'] = text
    text = []
    for i in dataset['text_user']:
        temp = str(i[1:-1]).split(',')
        text.append([t.strip()[1:-1] for t in temp])
    dataset['text_user'] = text
    x_t = dataset['text_job']
    user_t = dataset['text_user']
    y_t = dataset['label']
    sen_len_user = 50
    preprocess_user = Preprocess(x_t, sen_len_user, w2v_path="word2vec_model/word2vec1.model")
    embedding1 = preprocess_user.make_embedding(load=True)
    x = preprocess_user.sentence_word2idx()
    sen_len = 200
    preprocess = Preprocess(user_t, sen_len, w2v_path="word2vec_model/word2vec2.model")
    embedding2 = preprocess.make_embedding(load=True)
    user = preprocess.sentence_word2idx()
    y = preprocess_user.labels_to_tensor(y_t)
    test_acc_list, test_precision_list, test_recall_list, test_f1_list, test_auc_list = [], [], [], [], []
    train_acc_list, train_precision_list, train_recall_list, train_f1_list, train_auc_list = [], [], [], [], []
    train_runtime_list, test_runtime_list = [], []
    model_dir = './PJFNN_models'
    for seed in seed_list:
        print(f"\n========== 当前种子: {seed} ==========")
        set_all_seed(seed)
        train_x, test_x,val_x,train_user,test_user,val_user,train_y,test_y,val_y=train_test_val_split(x,user,y, 0.6, 0.2, 0.2)
        # dataset构建
        train_dataset = JobUserDataset(train_x, train_user, train_y)
        val_dataset = JobUserDataset(val_x, val_user, val_y)
        test_dataset = JobUserDataset(test_x, test_user, test_y)

        batch_size = 32
        # dataset导入
        train_loader = DataLoader(dataset= train_dataset, batch_size = batch_size, shuffle = False)
        val_loader = DataLoader(dataset = val_dataset, batch_size = batch_size, shuffle = False)
        test_loader =DataLoader(dataset = test_dataset, batch_size = batch_size, shuffle = False)

        fix_embedding = False
        model = PJFNN(embedding1, embedding2, dropout=0.7, channels=32, fix_embedding=fix_embedding)
        epoch = 20
        lr = 0.0001
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_name = 'PJFNN_seed_' + str(seed)
        start = time.perf_counter()
        best_acc, best_precision, best_recall, best_f1, best_auc = training(epoch, lr, train_loader, val_loader, model, device, model_name, model_dir)
        end = time.perf_counter()
        t = end - start
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60

        # 输出结果（验证集）
        print('best_acc',best_acc)
        print('best_precision',best_precision)
        print('best_recall',best_precision)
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
        model_str = model_dir + '/' + model_name + '.model'
        test_acc, test_auc, test_precision, test_recall, test_f1 = testing(
            torch.load(model_str), test_loader)
        end = time.perf_counter()
        t = end - start
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60

        print('test_acc', test_acc)
        print('test_precision', test_precision)
        print('test_recall', test_precision)
        print('test_f1', test_f1)
        print('test_auc', test_auc)
        print('testing time: ', str(h) + 'h' + str(m) + 'm' + str(s) + 's')
        test_acc_list.append(test_acc)
        test_precision_list.append(test_precision)
        test_recall_list.append(test_recall)
        test_f1_list.append(test_f1)
        test_auc_list.append(test_auc)
        test_runtime_list.append(str(h) + 'h' + str(m) + 'm' + str(s) + 's')
    save_results_to_txt(seed_list, train_acc_list, train_precision_list, train_recall_list, train_f1_list,
                        train_auc_list,
                        train_runtime_list, model_dir + '/results.txt', 'train')
    save_results_to_txt(seed_list, test_acc_list, test_precision_list, test_recall_list, test_f1_list, test_auc_list,
                        test_runtime_list, model_dir + '/results.txt', 'test')

#total parameter:19454449, trainable:19454449