import pandas as pd
import numpy as np
from tqdm import tqdm
import jieba
import jieba.posseg as pseg
import random
import time
from gensim.models import word2vec, Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, f1_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier,AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
import torch
from torch.utils import data
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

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
def show_result(y_true, y_prediction):
    accuracy = accuracy_score(y_true, y_prediction)
    precision = precision_score(y_true, y_prediction)
    recall = recall_score(y_true, y_prediction)
    f1 = f1_score(y_true, y_prediction)
    roc_auc = roc_auc_score(y_true, y_prediction)
    print('acc:',accuracy)
    print('precision:',precision)
    print('recall:',recall)
    print('f1:',f1)
    print('auc:',roc_auc)
    return accuracy, precision, recall, f1, roc_auc

def set_all_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_results_to_txt(seed_list, test_acc_list, test_precision_list,
                         test_recall_list, test_f1_list, test_auc_list,
                         runtime_list, txt_path, alg):
    lines = []
    if alg=='LogR':
        lines.append("============= 这是Logistic regression测试集的结果 ==============")
    elif alg=='LinR':
        lines.append("============= 这是Linear regression测试集的结果测试集的结果 ==============")
    elif alg=='AB':
        lines.append("============= 这是AdaBoost测试集的结果测试集的结果 ==============")
    elif alg=='DT':
        lines.append("============= 这是Decision Tree测试集的结果测试集的结果 ==============")
    else:
        lines.append("============= 这是GaussianNB测试集的结果 ==============")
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
    for _col in ['岗位描述', 'experience']:
        dataset[_col] = dataset[_col].fillna('').astype(str)
    stop_words = [line.strip() for line in open('stopwords/chinese_stopword.txt',encoding='UTF-8').readlines()]
    segment_job =[]
    for content in tqdm(dataset["岗位描述"].values):
        segment_job.append(list(jieba.cut(content)))
    dataset["text_job"] = segment_job
    segment_user = []
    for content in tqdm(dataset["experience"].values):
        segment_user.append(list(jieba.cut(content)))
    dataset["text_user"] = segment_user

    w2v_model = word2vec.Word2Vec(text_array, size=200, window=5, min_count=2, workers=8, iter=10, sg=1)
    w2v_model.save('autodl-fs/word2vec_shared.model')

    w2v_model = Word2Vec.load('../dataset/word2vec_all.model')
    emb_dim = w2v_model.wv.vector_size

    word_present_list = list(w2v_model.wv.index_to_key)
    word_present_set = set(word_present_list)

    dataset['text_user'] = dataset['text_user'].apply(lambda x:[i for i in x if i in word_present_set])

    def _avg_embed(tokens):
        if not tokens:
            return np.zeros((1, emb_dim))
        return np.mean([np.array(w2v_model.wv[i]).reshape(1, emb_dim) for i in tokens], axis=0)

    resume_vector_array = dataset['text_user'].apply(_avg_embed)

    resume_with_word2vec = np.zeros((1,emb_dim)) # 1×emb_dim 的零矩阵
    for idx in tqdm(range(len(resume_vector_array))):
        resume_with_word2vec = np.concatenate((resume_with_word2vec, resume_vector_array.values[idx]), axis=0)
    resume_with_word2vec = pd.DataFrame(resume_with_word2vec)

    dataset['text_job'] = dataset['text_job'].apply(lambda x:[i for i in x if i in word_present_set])
    job_text_vector_array = dataset['text_job'].apply(_avg_embed)

    job_text_with_word2vec = np.zeros((1,emb_dim))
    for idx in tqdm(range(len(job_text_vector_array))):
        try:
            job_text_with_word2vec = np.concatenate((job_text_with_word2vec, job_text_vector_array.values[idx]), axis=0)
        except:
            job_text_with_word2vec = np.concatenate((job_text_with_word2vec, np.zeros((1,emb_dim))), axis=0)
    job_text_with_word2vec = pd.DataFrame(job_text_with_word2vec)

    dataset['emb_job'] = job_text_vector_array
    dataset['emb_user'] = resume_vector_array

    X_t = []
    for i in range(0,len(dataset)):
        X_t.append(np.concatenate((dataset.loc[i,'emb_user'].tolist()[0],dataset.loc[i,'emb_job'].tolist()[0]), axis=0))

    Y_t = dataset.label.values.tolist()

    LogR_acc_list, LogR_precision_list, LogR_recall_list, LogR_f1_list, LogR_auc_list = [], [], [], [], []
    LinR_acc_list, LinR_precision_list, LinR_recall_list, LinR_f1_list, LinR_auc_list = [], [], [], [], []
    AB_acc_list, AB_precision_list, AB_recall_list, AB_f1_list, AB_auc_list = [], [], [], [], []
    DT_acc_list, DT_precision_list, DT_recall_list, DT_f1_list, DT_auc_list = [], [], [], [], []
    GNB_acc_list, GNB_precision_list, GNB_recall_list, GNB_f1_list, GNB_auc_list = [], [], [], [], []
    LogR_runtime_list, LinR_runtime_list , AB_runtime_list, DT_runtime_list, GNB_runtime_list = [], [], [], [], []
    model_dir = './machine_learning'
    for seed in tqdm(seed_list):
        print(f"\n========== 当前种子: {seed} ==========")
        set_all_seed(seed)
        X_train, X_test, Y_train, Y_test = train_test_split(X_t,Y_t,test_size=0.2)
        start_time = time.time()
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X_train, Y_train)
        runtime = time.time() - start_time
        y_pred = lr.predict(X_test)
        accuracy, precision, recall, f1, roc_auc = show_result(Y_test, y_pred)
        LogR_acc_list.append(accuracy)
        LogR_precision_list.append(precision)
        LogR_recall_list.append(recall)
        LogR_f1_list.append(f1)
        LogR_auc_list.append(roc_auc)
        LogR_runtime_list.append(runtime)

        '''
            GaussianNB (GNB)
        '''
        start_time = time.time()
        nb = GaussianNB()
        nb.fit(X_train, Y_train)
        runtime = time.time() - start_time
        y_pred = nb.predict(X_test)
        accuracy, precision, recall, f1, roc_auc = show_result(Y_test, y_pred)
        GNB_acc_list.append(accuracy)
        GNB_precision_list.append(precision)
        GNB_recall_list.append(recall)
        GNB_f1_list.append(f1)
        GNB_auc_list.append(roc_auc)
        GNB_runtime_list.append(runtime)

        '''
            DecisionTree (DT)
        '''
        start_time = time.time()
        dt = DecisionTreeClassifier()
        dt.fit(X_train, Y_train)
        runtime = time.time() - start_time
        y_pred = dt.predict(X_test)
        accuracy, precision, recall, f1, roc_auc = show_result(Y_test, y_pred)
        DT_acc_list.append(accuracy)
        DT_precision_list.append(precision)
        DT_recall_list.append(recall)
        DT_f1_list.append(f1)
        DT_auc_list.append(roc_auc)
        DT_runtime_list.append(runtime)

        '''
            AdaBoost (AB)
        '''
        start_time = time.time()
        ada = AdaBoostClassifier()
        ada.fit(X_train, Y_train)
        runtime = time.time() - start_time
        y_pred = ada.predict(X_test)
        accuracy, precision, recall, f1, roc_auc = show_result(Y_test, y_pred)
        AB_acc_list.append(accuracy)
        AB_precision_list.append(precision)
        AB_recall_list.append(recall)
        AB_f1_list.append(f1)
        AB_auc_list.append(roc_auc)
        AB_runtime_list.append(runtime)

        '''
            linearRegression LinR
        '''
        start_time = time.time()
        from sklearn.linear_model import LinearRegression
        lr = LinearRegression()
        lr.fit(X_train, Y_train)
        runtime = time.time() - start_time
        y_pred = lr.predict(X_test)
        y_pred = [0 if i<0.5 else 1 for i in y_pred]
        accuracy, precision, recall, f1, roc_auc = show_result(Y_test, y_pred)
        LinR_acc_list.append(accuracy)
        LinR_precision_list.append(precision)
        LinR_recall_list.append(recall)
        LinR_f1_list.append(f1)
        LinR_auc_list.append(roc_auc)
        LinR_runtime_list.append(runtime)
    save_results_to_txt(seed_list, LogR_acc_list, LogR_precision_list, LogR_recall_list, LogR_f1_list, LogR_auc_list,
                        LogR_runtime_list, model_dir + '/results.txt', 'LogR')
    save_results_to_txt(seed_list, LinR_acc_list, LinR_precision_list, LinR_recall_list, LinR_f1_list, LinR_auc_list,
                        LinR_runtime_list, model_dir + '/results.txt', 'LinR')
    save_results_to_txt(seed_list, AB_acc_list, AB_precision_list, AB_recall_list, AB_f1_list, AB_auc_list,
                        AB_runtime_list, model_dir + '/results.txt', 'AB')
    save_results_to_txt(seed_list, DT_acc_list, DT_precision_list, DT_recall_list, DT_f1_list, DT_auc_list,
                        DT_runtime_list, model_dir + '/results.txt', 'DT')
    save_results_to_txt(seed_list, GNB_acc_list, GNB_precision_list, GNB_recall_list, GNB_f1_list, GNB_auc_list,
                        GNB_runtime_list, model_dir + '/results.txt', 'GNB')
