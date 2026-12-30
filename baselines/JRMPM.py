import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import numpy as np
from tqdm import tqdm
import time
import pandas as pd
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, f1_score, classification_report

import torch
from torch.utils import data
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import jieba.posseg as pseg
import jieba

from gensim.models import word2vec, Word2Vec
from sklearn.model_selection import train_test_split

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

class Preprocess1():
    def __init__(self, sentences_list, sen_len, w2v_path="./w2v.model"):
        self.w2v_path = w2v_path
        self.sentences_list = sentences_list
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
        for i, word in enumerate(self.embedding.wv.key_to_index):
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

    def sentence_word2idx(self, sentences):
        sentence_list = []
        if len(sentences) < 10:
            for i in range(10-len(sentences)):
                sentences.append('')
        elif len(sentences) > 10:
            sentences = sentences[: 10]

        for i, sen in enumerate(sentences):
            sentence_idx = []
            for word in sen:
                if (word in self.word2idx.keys()):
                    sentence_idx.append(self.word2idx[word])
                else:
                    sentence_idx.append(self.word2idx[''])
            sentence_idx = self.pad_sentence(sentence_idx)
            sentence_list.append(sentence_idx)
        return torch.LongTensor(sentence_list)

    def sentencelist_2idx(self):
        return torch.stack([self.sentence_word2idx(sentence) for sentence in self.sentences_list], dim=0)

    def labels_to_tensor(self, y):
        return torch.LongTensor(y)

class JobUserDataset(data.Dataset):
    def __init__(self, job, job_m, job_len, user, user_m, user_len, label):
        self.job = job
        self.job_m = job_m
        self.job_len = job_len
        self.user = user
        self.user_m = user_m
        self.user_len = user_len
        self.label = label

    def __getitem__(self, idx):
        if self.label is None:
            return self.job[idx], self.job_m[idx], self.job_len[idx],self.user[idx], self.user_m[idx], self.user_len[idx]
        return self.job[idx], self.job_m[idx], self.job_len[idx],self.user[idx], self.user_m[idx], self.user_len[idx], self.label[idx]

    def __len__(self):
        return len(self.job)
def train_test_val_split(x1,x2,x3,x4,x5,x6,y, ratio_train, ratio_test, ratio_val):
    x1_train, x1_middle,x2_train, x2_middle,x3_train, x3_middle,x4_train, x4_middle,x5_train, x5_middle,x6_train, x6_middle,y_train, y_middle = train_test_split(x1,x2,x3,x4,x5,x6,y, test_size=1-ratio_train)
    ratio = ratio_val/(ratio_test + ratio_val)
    x1_test, x1_validation,x2_test, x2_validation,x3_test, x3_validation,x4_test, x4_validation,x5_test, x5_validation,x6_test, x6_validation,y_test, y_validation = train_test_split(x1_middle,x2_middle,x3_middle,x4_middle,x5_middle,x6_middle,y_middle, test_size=ratio)
    return x1_train, x1_test, x1_validation,x2_train, x2_test, x2_validation,x3_train, x3_test, x3_validation,x4_train, x4_test, x4_validation,x5_train, x5_test, x5_validation,x6_train, x6_test, x6_validation,y_train, y_test, y_validation


class JRMPM(torch.nn.Module):
    def __init__(self, word_embeddings_job, word_embeddings_user):
        super(JRMPM, self).__init__()
        self.word_embeddings_job = torch.nn.Embedding.from_pretrained(word_embeddings_job, padding_idx=0)
        self.word_embeddings_job.weight.requires_grad = False
        self.word_embeddings_user = torch.nn.Embedding.from_pretrained(word_embeddings_user, padding_idx=0)
        self.word_embeddings_user.weight.requires_grad = False

        self.expect_words_gru = torch.nn.GRU(input_size=WORD_EMBED_DIM, hidden_size=int(USER_EMBED_DIM / 2),
                                             num_layers=1, batch_first=True, bidirectional=True)
        self.job_words_gru = torch.nn.GRU(input_size=WORD_EMBED_DIM, hidden_size=int(USER_EMBED_DIM / 2),
                                          num_layers=1, batch_first=True, bidirectional=True)

        self.expect_sent_gru = torch.nn.GRU(input_size=USER_EMBED_DIM, hidden_size=USER_EMBED_DIM,
                                            num_layers=1, batch_first=True, bidirectional=False)
        self.job_sent_gru = torch.nn.GRU(input_size=USER_EMBED_DIM, hidden_size=USER_EMBED_DIM,
                                         num_layers=1, batch_first=True, bidirectional=False)

        self.expect_momery = torch.nn.Embedding(MAX_PROFILELEN, USER_EMBED_DIM)
        self.expect_momery.weight.requires_grad = True
        self.job_momery = torch.nn.Embedding(MAX_PROFILELEN, USER_EMBED_DIM)
        self.job_momery.weight.requires_grad = True

        self.expect_update_pi = torch.nn.Sequential(
            torch.nn.Linear(MAX_PROFILELEN, MAX_PROFILELEN, bias=False),
            torch.nn.Tanh(),
            torch.nn.Softmax(dim=-2)
        )
        self.job_update_pi = torch.nn.Sequential(
            torch.nn.Linear(MAX_PROFILELEN, MAX_PROFILELEN, bias=False),
            torch.nn.Tanh(),
            torch.nn.Softmax(dim=-2)
        )

        self.expect_g_update = torch.nn.Sequential(
            torch.nn.Linear(3 * USER_EMBED_DIM, 1, bias=False),
            torch.nn.Sigmoid()
        )
        self.job_g_update = torch.nn.Sequential(
            torch.nn.Linear(3 * USER_EMBED_DIM, 1, bias=False),
            torch.nn.Sigmoid()
        )

        self.expect_read_phi = torch.nn.Sequential(
            torch.nn.Linear(MAX_PROFILELEN, MAX_PROFILELEN, bias=False),
            torch.nn.Tanh(),
            torch.nn.Softmax(dim=-2)
        )
        self.job_read_phi = torch.nn.Sequential(
            torch.nn.Linear(MAX_PROFILELEN, MAX_PROFILELEN, bias=False),
            torch.nn.Tanh(),
            torch.nn.Softmax(dim=-2)
        )

        self.expect_g_read = torch.nn.Sequential(
            torch.nn.Linear(3 * USER_EMBED_DIM, 1, bias=False),
            torch.nn.Sigmoid()
        )
        self.job_g_read = torch.nn.Sequential(
            torch.nn.Linear(3 * USER_EMBED_DIM, 1, bias=False),
            torch.nn.Sigmoid()
        )

        self.MLP = torch.nn.Sequential(
            torch.nn.Linear(2 * MAX_PROFILELEN * USER_EMBED_DIM, MAX_PROFILELEN * USER_EMBED_DIM),
            torch.nn.Tanh(),
            torch.nn.Linear(MAX_PROFILELEN * USER_EMBED_DIM, 1),
            torch.nn.Sigmoid()
        )

    def __words_BiGRU__(self, profiles, isexpect=True, is_job=True):
        shape = profiles.shape
        profiles_ = profiles.contiguous().view([-1, shape[-1]])
        lens = (profiles_ > 0).sum(dim=-1)
        lens_sort, ind_sort = lens.sort(dim=0, descending=True)
        profiles_sort = profiles_[ind_sort]
        embeddings = self.word_embeddings_job if is_job else self.word_embeddings_user
        profile_embed = embeddings(profiles_sort).float()
        profile_pack = pack_padded_sequence(profile_embed, lens_sort.cpu(), batch_first=True)
        if isexpect:
            _, sent_hidden = self.expect_words_gru(profile_pack)
        else:
            _, sent_hidden = self.job_words_gru(profile_pack)
        sent_hidden = sent_hidden.permute(1, 0, 2).contiguous().view([-1, USER_EMBED_DIM])
        sent_hidden = sent_hidden[ind_sort].view([shape[0], shape[1], -1])
        return sent_hidden

    def __sents_GRU__(self, sent_hidden, isexpect=True):
        if isexpect:
            out, _ = self.expect_sent_gru(sent_hidden)
        else:
            out, _ = self.job_sent_gru(sent_hidden)
        return out

    def profile2sent(self, profiles, isexpect, is_job=True):
        return self.__sents_GRU__(self.__words_BiGRU__(profiles, isexpect, is_job), isexpect)
    def update(self, memory, a_sents, b_sents, col_mask, isexpect=True):
        if isexpect:
            beta = self.expect_update_pi(torch.bmm(memory, a_sents.permute(0, 2, 1)))
            gamma = self.expect_update_pi(torch.bmm(memory, b_sents.permute(0, 2, 1)))
        else:
            beta = self.job_update_pi(torch.bmm(memory, a_sents.permute(0, 2, 1)))
            gamma = self.job_update_pi(torch.bmm(memory, b_sents.permute(0, 2, 1)))
        i_update = torch.bmm(beta, a_sents) + torch.bmm(gamma, b_sents)
        if isexpect:
            g_update = self.expect_g_update(torch.cat([memory, i_update, memory * i_update], dim=-1))
        else:
            g_update = self.job_g_update(torch.cat([memory, i_update, memory * i_update], dim=-1))
        memory_update = g_update * memory + (1 - g_update) * memory
        shape = memory_update.shape
        memory_update_mask = (torch.unsqueeze(col_mask, 1) * memory_update.view([shape[0], -1])).view(shape)
        memory_noupdate_mask = (torch.unsqueeze(1. - col_mask, 1) * memory.contiguous().view([shape[0], -1])).view(
            shape)
        return memory_update_mask + memory_noupdate_mask
    def read(self, memory, hidden_last, a_sents, isexpect=True):
        if isexpect:
            alpha = self.expect_read_phi(torch.bmm(memory, (hidden_last * a_sents).permute(0, 2, 1)))
        else:
            alpha = self.job_read_phi(torch.bmm(memory, (hidden_last * a_sents).permute(0, 2, 1)))
        i_read = torch.bmm(alpha, memory)
        if isexpect:
            g_read = self.expect_g_read(torch.cat([a_sents, i_read, a_sents * i_read], dim=-1))
        else:
            g_read = self.job_g_read(torch.cat([a_sents, i_read, a_sents * i_read], dim=-1))
        hidden = g_read * i_read + (1 - g_read) * hidden_last
        return hidden
    def process_seq(self, a_profiles, b_seq_profiless, b_seq_lens, isexpect=True, is_job=True):
        batch_a_sents = self.profile2sent(a_profiles, isexpect, is_job)
        batch_memory = batch_hidden = self.profile2sent(a_profiles, not isexpect, is_job)
        for i in range(10):
            col_mask = torch.from_numpy((np.array(b_seq_lens.cpu()) - i > 0) + 0.).float().to(device)
            batch_b_sents = self.profile2sent(b_seq_profiless[:, i, :, :], not isexpect, is_job)
            batch_memory = self.update(batch_memory, batch_a_sents, batch_b_sents, col_mask, isexpect)
            batch_hidden = self.read(batch_memory, batch_hidden, batch_a_sents, isexpect)
        return batch_hidden
    def predict(self, expect_hidden, job_hidden):
        expect_hidden_ = expect_hidden.reshape([expect_hidden.shape[0], -1])
        job_hidden_ = job_hidden.reshape([job_hidden.shape[0], -1])
        return self.MLP(torch.cat([expect_hidden_, job_hidden_], -1))

    def forward(self, job1, job2, job3, user1, user2, user3):
        job_hidden = self.process_seq(job1.long().unsqueeze(1), job3.long().unsqueeze(2), job2.long(), is_job=True)
        user_hidden = self.process_seq(user1.long().unsqueeze(1), user3.long().unsqueeze(2), user2.long(), is_job=False)
        x = self.predict(job_hidden, user_hidden).squeeze(1)
        return x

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

    for epoch in tqdm(range(n_epoch)):
        start_time = time.time()
        total_loss, total_acc = 0, 0
        pred_label = []
        y_label = []
        for i, (jobs1, jobs2, jobs3, users1, users2, users3, labels) in enumerate(valid):
            jobs1 = jobs1.to(torch.float32)
            jobs1 = jobs1.to(device)

            jobs2 = jobs2.to(torch.float32)
            jobs2 = jobs2.to(device)

            jobs3 = jobs3.to(torch.float32)
            jobs3 = jobs3.to(device)

            users1 = users1.to(torch.float32)
            users1 = users1.to(device)

            users2 = users2.to(torch.float32)
            users2 = users2.to(device)

            users3 = users3.to(torch.float32)
            users3 = users3.to(device)

            labels = labels.to(torch.float32)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(jobs1, jobs2, jobs3, users1, users2, users3)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pred_label.extend([0 if i < 0.5 else 1 for i in list(outputs.cpu().detach().numpy())])
            y_label.extend(list(labels.cpu().detach().numpy()))
        train_losses = total_loss / t_batch
        train_acc = accuracy_score(y_label, pred_label)
        train_precision = precision_score(y_label, pred_label)
        train_recall = recall_score(y_label, pred_label)
        train_auc = roc_auc_score(y_label, pred_label)
        train_f1 = f1_score(y_label, pred_label)
        print('[ Epoch{}: {}/{}] '.format(epoch + 1, i + 1, t_batch))
        print('\nTrain | Loss:{:.5f} ACC:{:.5f} Precision:{:.5f} Recall:{:.5f} AUC:{:.5f} F1:{:.5f} Time:{:.6f}'.format(
            train_losses, train_acc, train_precision, train_recall, train_auc, train_f1, time.time() - start_time))

        # evaluation
        model.eval()
        with torch.no_grad():
            pred_label = []
            y_label = []
            total_loss, total_acc = 0, 0
            for i, (jobs1, jobs2, jobs3, users1, users2, users3, labels) in enumerate(valid):
                jobs1 = jobs1.to(torch.float32)
                jobs1 = jobs1.to(device)

                jobs2 = jobs2.to(torch.float32)
                jobs2 = jobs2.to(device)

                jobs3 = jobs3.to(torch.float32)
                jobs3 = jobs3.to(device)

                users1 = users1.to(torch.float32)
                users1 = users1.to(device)

                users2 = users2.to(torch.float32)
                users2 = users2.to(device)

                users3 = users3.to(torch.float32)
                users3 = users3.to(device)

                labels = labels.to(torch.float32)
                labels = labels.to(device)

                outputs = model(jobs1, jobs2, jobs3, users1, users2, users3)

                loss = criterion(outputs, labels)
                total_loss += loss.item()
                pred_label.extend([0 if i < 0.5 else 1 for i in list(outputs.cpu().detach().numpy())])
                y_label.extend(list(labels.cpu().detach().numpy()))

            val_losses = total_loss / v_batch
            val_acc = accuracy_score(y_label, pred_label)
            val_precision = precision_score(y_label, pred_label)
            val_recall = recall_score(y_label, pred_label)
            val_auc = roc_auc_score(y_label, pred_label)
            val_f1 = f1_score(y_label, pred_label)
            print(
                '\nVal | Loss:{:.5f} ACC:{:.5f} Precision:{:.5f} Recall:{:.5f} AUC:{:.5f} F1:{:.5f} Time:{:.6f}'.format(
                    val_losses, val_acc, val_precision, val_recall, val_auc, val_f1, time.time() - start_time))
            if val_acc > best_acc:
                best_acc = val_acc
                best_precision = val_precision
                best_recall = val_recall
                best_f1 = val_f1
                best_auc = val_auc
                torch.save(model, "{}/{}.model".format(model_dir, model_name))
                print(
                    'save model with acc: {:.3f}, recall: {:.3f}, auc: {:.3f}'.format(best_acc, best_recall, best_auc))
        print('------------------------------------------------------')
        model.train()
    return best_acc, best_precision, best_recall, best_f1, best_auc
def testing(model, test_loader):
    pred_label = []
    y_label = []
    model.eval()
    with torch.no_grad():
        for i, (jobs1, jobs2, jobs3, users1, users2, users3,labels) in enumerate(test_loader):
            jobs1 = jobs1.to(torch.float32)
            jobs1 = jobs1.to(device)

            jobs2 = jobs2.to(torch.float32)
            jobs2 = jobs2.to(device)

            jobs3 = jobs3.to(torch.float32)
            jobs3 = jobs3.to(device)

            users1 = users1.to(torch.float32)
            users1 = users1.to(device)

            users2 = users2.to(torch.float32)
            users2 = users2.to(device)

            users3 = users3.to(torch.float32)
            users3 = users3.to(device)

            labels = labels.to(torch.float32)
            labels = labels.to(device)

            outputs = model(jobs1, jobs2, jobs3, users1, users2, users3)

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

    dataset = pd.read_csv('../dataset/raw_data.csv', dtype = {'UserID': 'str', 'JobID': 'str','label': 'str'})
    segment_job =[]
    for content in tqdm(dataset["岗位描述"].values):
        segment_job.append(list(jieba.cut(content)))
    dataset["text_job"] = segment_job
    segment_user = []
    for content in tqdm(dataset["experience"].values):
        segment_user.append(list(jieba.cut(content)))
    dataset["text_user"] = segment_user
    dataset_pos = dataset[dataset.label == '1']
    memory_list_u = {}
    memory_num_u = {}
    groups = dataset_pos.groupby("UserID")
    for idx, group in tqdm(groups):
        seq_len = len(group)
        memory_num_u[idx] = seq_len
        seq_list = []
        for text in group.text_job:
            seq_list.append(text)
        memory_list_u[idx] = seq_list

    memory_list_j = {}
    memory_num_j = {}
    groups = dataset_pos.groupby("JobID")
    for idx, group in tqdm(groups):
        seq_len = len(group)
        memory_num_j[idx] = seq_len
        seq_list = []
        for text in group.text_user:
            seq_list.append(text)
        memory_list_j[idx] = seq_list

    list1 = []
    list2 = []
    list3 = []
    list4 = []

    for i in range(len(dataset)):
        userid = dataset.loc[i,'UserID']
        jobid = dataset.loc[i, 'JobID']
        list1.append(memory_num_u[userid])
        list2.append(memory_list_u[userid])
        try:
            list3.append(memory_num_j[jobid])
            list4.append(memory_list_j[jobid])
        except:
            list3.append(0)
            list4.append([])

    dataset['memory_num_u'] = list1
    dataset['memory_list_u'] = list2
    dataset['memory_num_j'] = list3
    dataset['memory_list_j'] =list4

    x_t1 = dataset['text_job']
    x_t2 = dataset['memory_num_u']
    x_t3 = dataset['memory_list_u']

    user_t1 = dataset['text_user']
    user_t2 = dataset['memory_num_j']
    user_t3 = dataset['memory_list_j']

    y_t = dataset['label']

    sen_len_job = 200
    preprocess_job1 = Preprocess(x_t1, sen_len_job, w2v_path="word2vec_model/word2vec1.model")
    embedding1 = preprocess_job1.make_embedding(load=True)
    job1 = preprocess_job1.sentence_word2idx()
    job2 = torch.LongTensor(x_t2)

    preprocess_job3 = Preprocess1(x_t3, sen_len_job, w2v_path="word2vec_model/word2vec1.model")
    embedding3 = preprocess_job3.make_embedding(load=True)
    job3 = preprocess_job3.sentencelist_2idx()
    sen_len_user = 200
    preprocess_user1 = Preprocess(user_t1, sen_len_user, w2v_path="word2vec_model/word2vec2.model")
    embedding4 = preprocess_user1.make_embedding(load=True)
    user1 = preprocess_user1.sentence_word2idx()
    user2 = torch.LongTensor(user_t2)
    preprocess_user3 = Preprocess1(user_t1, sen_len_user, w2v_path="word2vec_model/word2vec2.model")
    embedding6 = preprocess_user3.make_embedding(load=True)
    user3 = preprocess_user3.sentencelist_2idx()
    y_t1 = [int (num) for num in y_t]
    y = torch.LongTensor(y_t1)

    test_acc_list, test_precision_list, test_recall_list, test_f1_list, test_auc_list = [], [], [], [], []
    train_acc_list, train_precision_list, train_recall_list, train_f1_list, train_auc_list = [], [], [], [], []
    train_runtime_list, test_runtime_list = [], []
    model_dir = './JRMPM_models'
    for seed in tqdm(seed_list):
        print(f"\n========== 当前种子: {seed} ==========")
        set_all_seed(seed)
        x1_train, x1_test, x1_validation,x2_train, x2_test, x2_validation,x3_train, x3_test, x3_validation,x4_train, x4_test, x4_validation,x5_train, x5_test, x5_validation,x6_train, x6_test, x6_validation,y_train, y_test, y_validation = train_test_val_split(job1,job2,job3,user1,user2,user3,y, 0.6, 0.2, 0.2)

        # build dataset
        train_dataset = JobUserDataset(x1_train, x2_train, x3_train,x4_train,x5_train,x6_train,y_train)
        val_dataset = JobUserDataset(x1_test, x2_test, x3_test,x4_test,x5_test,x6_test,y_test)
        test_dataset = JobUserDataset(x1_validation, x2_validation, x3_validation,x4_validation,x5_validation,x6_validation,y_validation)
        # save dataset
        # torch.save(train_dataset, "baseline_dataset/train_1.dataset")
        # torch.save(val_dataset, "baseline_dataset/val_1.dataset")
        # torch.save(test_dataset, "baseline_dataset/test_1.dataset")

        # load dataset
        # train_dataset = torch.load("baseline_dataset/train_1.dataset")
        # val_dataset = torch.load("baseline_dataset/val_1.dataset")
        # test_dataset = torch.load("baseline_dataset/test_1.dataset")

        batch_size = 32
        train_loader = DataLoader(dataset= train_dataset, batch_size = batch_size, shuffle = False)
        val_loader = DataLoader(dataset = val_dataset, batch_size = batch_size, shuffle = False)
        test_loader =DataLoader(dataset = test_dataset, batch_size = batch_size, shuffle = False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        WORD_EMBED_DIM = 200
        USER_EMBED_DIM = 200

        MAX_PROFILELEN = 1
        MAX_TERMLEN = 30

        fix_embedding = False
        model = JRMPM(embedding1, embedding4)
        epoch = 20
        lr = 0.001
        model_name = 'JRMPM_seed_' + str(seed)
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
#total parameter:20342005, trainable:928005