# -*- coding: utf-8 -*-
"""
confit.py
=========
ConFit 算法迁移版 —— 使用本文件夹的 data.csv（Resume Job Matching Dataset @ Hugging face）。

"""

import os
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import AutoModel
from sklearn.metrics import (accuracy_score, roc_auc_score, recall_score,
                             precision_score, f1_score)

from common import (BASE_DIR, RESUME_FIELDS, JOB_FIELDS,
                    set_all_seed, resolve_bert_path, safe_auc,
                    load_dataset_and_tokenizer, build_loaders,
                    save_results_to_txt)

class DoubleEmbeddingOutput:
    def __init__(self, coarse_embedding, finegrained_embedding):
        self.coarse_embedding = coarse_embedding
        self.finegrained_embedding = finegrained_embedding

class ConFitModel(nn.Module):
    def __init__(self, bert_path, num_resume_features, num_job_features,
                 word_emb_dim=768, hidden_size=768, num_heads=8,
                 num_encoder_layers=1, num_suit_encoder_layers=1,
                 dropout=0.1, embedding_method="average_pool",
                 do_normalize=True, temperature=1.0, share_encoder=True):
        super(ConFitModel, self).__init__()
        assert embedding_method in ["average_pool", "cls_token"]
        self.embedding_method = embedding_method
        self.do_normalize = do_normalize
        self.temperature = temperature
        self.bert_resume = AutoModel.from_pretrained(bert_path)
        self.bert_job = self.bert_resume if share_encoder else AutoModel.from_pretrained(bert_path)
        for p in self.bert_resume.parameters():
            p.requires_grad = True
        for p in self.bert_job.parameters():
            p.requires_grad = True

        self.resume_interaction_encoder = self._build_encoder(
            word_emb_dim, hidden_size, num_heads, dropout, num_encoder_layers)
        self.resume_merge_layer = nn.Linear(num_resume_features, 1)
        self.job_interaction_encoder = self._build_encoder(
            word_emb_dim, hidden_size, num_heads, dropout, num_encoder_layers)
        self.job_merge_layer = nn.Linear(num_job_features, 1)

        suit_layers = max(num_suit_encoder_layers, 1)
        self.resume_suitability_encoder = self._build_encoder(
            word_emb_dim, hidden_size, num_heads, dropout, suit_layers)
        self.resume_suitability_merge_layer = nn.Linear(num_resume_features, 1)
        self.job_suitability_encoder = self._build_encoder(
            word_emb_dim, hidden_size, num_heads, dropout, suit_layers)
        self.job_suitability_merge_layer = nn.Linear(num_job_features, 1)

        self.logit_scale = nn.Parameter(torch.ones([]) * 1.0)

    @staticmethod
    def _build_encoder(d_model, hidden, nhead, dropout, num_layers):
        return nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=hidden,
                dropout=dropout, batch_first=True, norm_first=False
            ),
            num_layers=num_layers
        )

    def average_pool(self, last_hidden_states, attention_mask):
        last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
        denom = attention_mask.sum(dim=1)[..., None].clamp(min=1)
        return last_hidden.sum(dim=1) / denom

    def _get_encoder_embedding(self, model, input_ids, attention_mask):
        out = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.embedding_method == "cls_token":
            return out[:, 0, :]
        return self.average_pool(out, attention_mask)

    def _encode_side(self, field_ids, field_mask, bert_model,
                     interaction_encoder, merge_layer,
                     suitability_encoder, suitability_merge_layer):
        B, num_f, L = field_ids.shape
        flat_ids = field_ids.reshape(B * num_f, L)
        flat_mask = field_mask.reshape(B * num_f, L)
        field_vec = self._get_encoder_embedding(bert_model, flat_ids, flat_mask)
        field_vec = field_vec.reshape(B, num_f, -1)

        inter = interaction_encoder(field_vec)
        coarse_vec = merge_layer(inter.permute(0, 2, 1)).squeeze(-1)

        suit = suitability_encoder(field_vec)
        fine_vec = suitability_merge_layer(suit.permute(0, 2, 1)).squeeze(-1)

        if self.do_normalize:
            coarse_vec = F.normalize(coarse_vec, p=2, dim=-1)
            fine_vec = F.normalize(fine_vec, p=2, dim=-1)
        return DoubleEmbeddingOutput(coarse_vec, fine_vec)

    def forward(self, r_ids, r_mask, j_ids, j_mask):
        resume_out = self._encode_side(
            r_ids, r_mask, self.bert_resume,
            self.resume_interaction_encoder, self.resume_merge_layer,
            self.resume_suitability_encoder, self.resume_suitability_merge_layer)
        job_out = self._encode_side(
            j_ids, j_mask, self.bert_job,
            self.job_interaction_encoder, self.job_merge_layer,
            self.job_suitability_encoder, self.job_suitability_merge_layer)
        return resume_out, job_out

    def score(self, resume_vec, job_vec):
        cos = F.cosine_similarity(resume_vec, job_vec, dim=-1)
        return self.logit_scale * cos / self.temperature


def supervised_contrastive_loss(resume_vec, job_vec, labels, temperature=0.1):
    sim = torch.matmul(resume_vec, job_vec.t()) / temperature        # (B, B)
    targets = torch.arange(sim.size(0), device=sim.device)
    labels_f = labels.float()
    loss_r = F.cross_entropy(sim, targets, reduction="none")
    loss_j = F.cross_entropy(sim.t(), targets, reduction="none")
    ok = (labels_f == 1).float()
    per_sample = (loss_r + loss_j) / 2.0 * ok
    return per_sample.sum() / ok.sum().clamp(min=1)


def _unpack(batch, device):
    r_ids, r_mask, j_ids, j_mask, labels = batch
    return (r_ids.to(device), r_mask.to(device), j_ids.to(device),
            j_mask.to(device), labels.to(torch.float32).to(device))


def training(n_epoch, lr, train, valid, model, device, model_name, model_dir,
             alpha=0.1, contrast_temperature=0.1, patience=8, min_delta=1e-4):
    model.to(device)
    model.train()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epoch, 1))
    best_acc = best_precision = best_recall = best_f1 = best_auc = 0.0
    no_improve = 0
    os.makedirs(model_dir, exist_ok=True)

    for epoch in range(n_epoch):
        start_time = time.time()
        model.train()
        for batch in train:
            r_ids, r_mask, j_ids, j_mask, labels = _unpack(batch, device)
            optimizer.zero_grad()
            resume_out, job_out = model(r_ids, r_mask, j_ids, j_mask)
            logits = model.score(resume_out.coarse_embedding, job_out.coarse_embedding)
            probs = torch.sigmoid(logits)
            bce_loss = criterion(probs, labels)
            con_loss = supervised_contrastive_loss(
                resume_out.coarse_embedding, job_out.coarse_embedding,
                labels, contrast_temperature)
            loss = bce_loss + alpha * con_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

        model.eval()
        pred_label, pred_score, y_label = [], [], []
        with torch.no_grad():
            for batch in valid:
                r_ids, r_mask, j_ids, j_mask, labels = _unpack(batch, device)
                resume_out, job_out = model(r_ids, r_mask, j_ids, j_mask)
                logits = model.score(resume_out.coarse_embedding, job_out.coarse_embedding)
                probs = torch.sigmoid(logits)
                scores = probs.cpu().numpy()
                pred_score.extend(scores)
                pred_label.extend([0 if s < 0.5 else 1 for s in scores])
                y_label.extend(labels.cpu().numpy())
        val_acc = accuracy_score(y_label, pred_label)
        val_precision = precision_score(y_label, pred_label, zero_division=0)
        val_recall = recall_score(y_label, pred_label, zero_division=0)
        val_f1 = f1_score(y_label, pred_label, zero_division=0)
        val_auc = safe_auc(y_label, pred_score)
        print("\nVal | Epoch {}/{} ACC:{:.4f} P:{:.4f} R:{:.4f} F1:{:.4f} "
              "AUC:{:.4f} Time:{:.2f}s".format(
                  epoch + 1, n_epoch, val_acc, val_precision, val_recall,
                  val_f1, val_auc, time.time() - start_time))
        if val_auc > best_auc + min_delta:
            best_acc, best_precision = val_acc, val_precision
            best_recall, best_f1, best_auc = val_recall, val_f1, val_auc
            torch.save(model.state_dict(), os.path.join(model_dir, model_name + ".pt"))
            no_improve = 0
            print("  save best model with auc: {:.4f}".format(best_auc))
        else:
            no_improve += 1
            print("  no auc improvement {}/{}".format(no_improve, patience))
            if no_improve >= patience:
                print("Early stopping at epoch {}".format(epoch + 1))
                break
        scheduler.step()
    return best_acc, best_precision, best_recall, best_f1, best_auc


def testing(model, test_loader, device):
    pred_label, pred_score, y_label = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            r_ids, r_mask, j_ids, j_mask, labels = _unpack(batch, device)
            resume_out, job_out = model(r_ids, r_mask, j_ids, j_mask)
            logits = model.score(resume_out.coarse_embedding, job_out.coarse_embedding)
            probs = torch.sigmoid(logits)
            scores = probs.cpu().numpy()
            pred_score.extend(scores)
            pred_label.extend([0 if s < 0.5 else 1 for s in scores])
            y_label.extend(labels.cpu().numpy())
    acc = accuracy_score(y_label, pred_label)
    p = precision_score(y_label, pred_label, zero_division=0)
    r = recall_score(y_label, pred_label, zero_division=0)
    f1 = f1_score(y_label, pred_label, zero_division=0)
    auc = safe_auc(y_label, pred_score)
    return acc, auc, p, r, f1

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]
    print("Device:", device)
    print("Seeds:", seed_list)

    bert_path = resolve_bert_path(args.bert_path)
    print("BERT path:", bert_path)
    print("Fields: resume({})={}".format(len(RESUME_FIELDS), RESUME_FIELDS))
    print("Fields: job({})={}".format(len(JOB_FIELDS), JOB_FIELDS))

    df, tokenizer = load_dataset_and_tokenizer(args.max_samples, bert_path)
    model_dir = os.path.join(BASE_DIR, "ConFit_models")
    os.makedirs(model_dir, exist_ok=True)

    tr_acc, tr_p, tr_r, tr_f1, tr_auc, tr_rt = [], [], [], [], [], []
    te_acc, te_p, te_r, te_f1, te_auc = [], [], [], [], []

    for seed in seed_list:
        print("\n========== 当前种子: {} ==========".format(seed))
        set_all_seed(seed)
        train_loader, val_loader, test_loader = build_loaders(
            df, tokenizer, args.batch_size, args.max_field_len, seed)

        model = ConFitModel(
            bert_path=bert_path,
            num_resume_features=len(RESUME_FIELDS),
            num_job_features=len(JOB_FIELDS),
            word_emb_dim=args.word_emb_dim,
            hidden_size=args.hidden_size,
            num_heads=args.num_heads,
            num_encoder_layers=args.num_encoder_layers,
            num_suit_encoder_layers=args.num_suit_encoder_layers,
            dropout=args.dropout,
            do_normalize=True,
            temperature=args.temperature,
            share_encoder=True,
        )
        if seed == seed_list[0]:
            print("Model parameters: {:,}".format(sum(p.numel() for p in model.parameters())))

        model_name = "confit_seed_{}".format(seed)
        start = time.perf_counter()
        best = training(args.epochs, args.lr, train_loader, val_loader, model,
                        device, model_name, model_dir,
                        alpha=args.alpha, contrast_temperature=args.temperature,
                        patience=args.patience)
        train_time = time.perf_counter() - start
        print("\n[Val best] acc={:.4f} p={:.4f} r={:.4f} f1={:.4f} auc={:.4f}".format(*best))
        print("Training time: {:.2f}s".format(train_time))

        ckpt = os.path.join(model_dir, model_name + ".pt")
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=device))
        test_metrics = testing(model, test_loader, device)
        print("[Test] acc={:.4f} auc={:.4f} p={:.4f} r={:.4f} f1={:.4f}".format(*test_metrics))

        tr_acc.append(best[0]); tr_p.append(best[1]); tr_r.append(best[2])
        tr_f1.append(best[3]); tr_auc.append(best[4]); tr_rt.append("{:.2f}s".format(train_time))
        te_acc.append(test_metrics[0]); te_auc.append(test_metrics[1])
        te_p.append(test_metrics[2]); te_r.append(test_metrics[3]); te_f1.append(test_metrics[4])

    print("\n\n============== ConFit 所有种子汇总 ==============")
    save_results_to_txt(seed_list, tr_acc, tr_p, tr_r, tr_f1, tr_auc, tr_rt,
                        os.path.join(model_dir, "results.txt"), "train", title="ConFit")
    save_results_to_txt(seed_list, te_acc, te_p, te_r, te_f1, te_auc, ["-"] * len(seed_list),
                        os.path.join(model_dir, "results.txt"), "test", title="ConFit")
    print("\n=== confit.py 运行完成（共 {} 个种子）===".format(len(seed_list)))


def parse_args():
    parser = argparse.ArgumentParser(description="ConFit 迁移版（data.csv，Resume Job Matching Dataset）")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="只读取前 N 条样本（快速验证），默认全量")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-field-len", type=int, default=64,
                        help="每个字段的 BERT 最大 token 数，英文长文本建议 64")
    parser.add_argument("--word-emb-dim", type=int, default=768)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-encoder-layers", type=int, default=1)
    parser.add_argument("--num-suit-encoder-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.1, help="监督对比损失权重")
    parser.add_argument("--patience", type=int, default=8, help="验证 AUC 早停耐心")
    parser.add_argument("--bert-path", type=str, default=None,
                        help="自定义 BERT 目录；默认自动优先英文 bert-base-cased")
    parser.add_argument("--seeds", type=str, default="**,**,**")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
#Model parameters: 122,496,799