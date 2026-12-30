# -*- coding: utf-8 -*-
"""
common.py
=========
ConFit 算法迁移到「Resume Job Matching Dataset @ Hugging face / data.csv」的数据层与工具层。
"""
import os
import json
import random
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils import data
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score, recall_score,
                             precision_score, f1_score)
from transformers import AutoTokenizer
warnings.filterwarnings("ignore")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(BASE_DIR)
DATASET_PATH = os.path.join(BASE_DIR, "data.csv")
SPLIT_SEED = 2023


def resolve_bert_path(custom=None):
    if custom:
        return custom
    candidates = [
        os.path.join(BASE_DIR, "BERT", "bert-base-cased"),
        os.path.join(CODE_DIR, "SimCSE", "BERT", "bert-base-cased"),
    ]
    for p in candidates:
        if os.path.isfile(os.path.join(p, "config.json")) or os.path.isfile(os.path.join(p, "bert_config.json")):
            return p
    return candidates[1]


BERT_PATH = resolve_bert_path()
RESUME_FIELDS = [
    "candidate_id",
    "target_position",
    "inferred_category",
    "education_text",
    "experience_text",
    "clean_skills_candidate",
    "years_experience",
]
JOB_FIELDS = [
    "job_id",
    "job_title",
    "category",
    "job_description",
    "clean_skills_job",
    "years_required",
]

def set_all_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_test_val_split(x1, ratio_train, ratio_test, ratio_val, seed=SPLIT_SEED):
    x1_train, x1_middle = train_test_split(x1, test_size=1 - ratio_train, random_state=seed)
    ratio = ratio_val / (ratio_test + ratio_val)
    x1_test, x1_validation = train_test_split(x1_middle, test_size=ratio, random_state=seed)
    return x1_train, x1_test, x1_validation


def safe_auc(y_true, y_score):
    if len(set(y_true)) < 2:
        return 0.5
    return roc_auc_score(y_true, y_score)


def _safe_str(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v)
    return "" if s.lower() == "nan" else s


def normalize_skills(v):
    s = _safe_str(v).strip()
    if not s:
        return ""
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return ", ".join(str(x).strip() for x in parsed if str(x).strip())
        except (ValueError, TypeError):
            pass
    return s.replace('"', "").strip("[]").strip()


def dataset_construction(df, resume_fields=RESUME_FIELDS, job_fields=JOB_FIELDS):
    resume_list, job_list, labels = [], [], []
    skill_cols = {"clean_skills_candidate", "clean_skills_job"}
    for _, row in df.iterrows():
        r_fields = []
        for name in resume_fields:
            val = normalize_skills(row.get(name)) if name in skill_cols else _safe_str(row.get(name))
            r_fields.append("{}：{}".format(name, val))
        j_fields = []
        for name in job_fields:
            val = normalize_skills(row.get(name)) if name in skill_cols else _safe_str(row.get(name))
            j_fields.append("{}：{}".format(name, val))
        resume_list.append(r_fields)
        job_list.append(j_fields)
        labels.append(int(row["label"]))
    return resume_list, job_list, labels


def save_results_to_txt(seed_list, acc_list, p_list, r_list, f1_list, auc_list,
                        runtime_list, txt_path, state, title="结果"):
    lines = ["============= {} - {} ==============".format(title,
             "验证集最优" if state == "train" else "测试集")]
    lines.append("----- 每个种子明细 -----")
    for seed, acc, p, r, f1, auc, rt in zip(seed_list, acc_list, p_list, r_list,
                                            f1_list, auc_list, runtime_list):
        lines.append("seed={:3d} | acc={:.4f} | precision={:.4f} | recall={:.4f} | "
                     "f1={:.4f} | auc={:.4f} | runtime={}".format(
                         seed, acc, p, r, f1, auc, rt))
    lines.append("\n----- 汇总统计（mean ± std）-----")
    for name, lst in [("acc", acc_list), ("precision", p_list), ("recall", r_list),
                      ("f1", f1_list), ("auc", auc_list)]:
        lines.append("{:10s}: {:.4f} ± {:.4f}".format(name, np.mean(lst), np.std(lst)))
    content = "\n".join(lines)
    with open(txt_path, "a", encoding="utf-8") as f:
        f.write(content + "\n")
    print(content)

def load_dataset_and_tokenizer(max_samples=None, bert_path=None):
    print("Loading dataset:", DATASET_PATH)
    df = pd.read_csv(DATASET_PATH, dtype={"candidate_id": "str", "job_id": "str", "label": "int"},
                     nrows=max_samples)
    print("Dataset shape:", df.shape)

    for f in RESUME_FIELDS + JOB_FIELDS:
        if f not in df.columns:
            print("  [warn] 字段 '{}' 不在数据集中，将用空串填充".format(f))
            df[f] = ""
    path = resolve_bert_path(bert_path)
    print("Loading tokenizer from:", path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    return df, tokenizer


class MultiFieldDataset(data.Dataset):
    def __init__(self, resume_fields, job_fields, labels, tokenizer, max_field_len=32):
        self.resume_fields = resume_fields
        self.job_fields = job_fields
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_field_len = max_field_len

    def __len__(self):
        return len(self.labels)

    def _tokenize_fields(self, fields):
        enc = self.tokenizer(
            fields, padding="max_length", truncation=True,
            max_length=self.max_field_len, return_tensors="pt"
        )
        return enc["input_ids"], enc["attention_mask"]

    def __getitem__(self, idx):
        r_ids, r_mask = self._tokenize_fields(self.resume_fields[idx])
        j_ids, j_mask = self._tokenize_fields(self.job_fields[idx])
        return r_ids, r_mask, j_ids, j_mask, float(self.labels[idx])


def build_loaders(df, tokenizer, batch_size, max_field_len, seed):
    train_df, test_df, val_df = train_test_val_split(df, 0.6, 0.2, 0.2, SPLIT_SEED)
    print("Train/Val/Test:", len(train_df), len(val_df), len(test_df))
    tr_r, tr_j, tr_y = dataset_construction(train_df)
    vl_r, vl_j, vl_y = dataset_construction(val_df)
    te_r, te_j, te_y = dataset_construction(test_df)
    from torch.utils.data import DataLoader
    train_ds = MultiFieldDataset(tr_r, tr_j, tr_y, tokenizer, max_field_len)
    val_ds = MultiFieldDataset(vl_r, vl_j, vl_y, tokenizer, max_field_len)
    test_ds = MultiFieldDataset(te_r, te_j, te_y, tokenizer, max_field_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
