"""
按「rank=1 正样本 + 不相关 job 负样本」配对规则构建精简版 data.csv。

规则：
  1. 正样本：matches 中每个 candidate_id 的 candidate_rank == 1 记录
     （即 final_score 最高的一条），label = 1。
  2. 负样本：同一 candidate_id，从 job 表中剔除该 candidate 在 matches 中
     出现过的所有 job_id 后，随机挑选 1 个不相关 job_id，label = 0。
  3. matches 仅用于匹配正负样本与生成 label，其所有列均不进入 data.csv。
  4. 用 candidate_id / job_id 从 cv / job 表读取指定特征补入样本：
       cv : target_position, resume_text, clean_skills, education_text,
            experience_text, years_experience, inferred_category
       job: job_title, category, job_description, clean_skills, years_required
     同名列 clean_skills 按来源加 _candidate / _job 后缀，其余保持英文原列名。
     candidate_id / job_id 作为关联键保留，label 为 0/1。
"""

import argparse
import csv
import os
import random
from collections import defaultdict
import pandas as pd, json

CV_KEEP = [
    'target_position', 'resume_text', 'clean_skills', 'education_text',
    'experience_text', 'years_experience', 'inferred_category',
]
JOB_KEEP = [
    'job_title', 'category', 'job_description', 'clean_skills', 'years_required',
]


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames


def main():
    parser = argparse.ArgumentParser(description='构建 rank=1 正样本 + 不相关 job 负样本数据集')
    parser.add_argument('--data-dir', default='../dataset/Resume Job Matching Dataset @ Hugging face')
    parser.add_argument('--cv', default='cv.csv')
    parser.add_argument('--job', default='job.csv')
    parser.add_argument('--matches', default='matches.csv')
    parser.add_argument('--out', default='data.csv')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--strict', action='store_true',
                        help='严格要求 job_id 精确命中 job 表；样例独立抽样时可关闭')
    args = parser.parse_args()

    def resolve(p):
        return p if os.path.isabs(p) else os.path.join(args.data_dir, p)

    cv_rows, _ = read_csv(resolve(args.cv))
    job_rows, _ = read_csv(resolve(args.job))
    match_rows, _ = read_csv(resolve(args.matches))

    cv_map = {str(r['candidate_id']): r for r in cv_rows}
    job_map = {str(r['job_id']): r for r in job_rows}

    # 同名列仅 clean_skills，按来源加后缀区分
    cv_out_cols = [c + '_candidate' if c in JOB_KEEP else c for c in CV_KEEP]
    job_out_cols = [c + '_job' if c in CV_KEEP else c for c in JOB_KEEP]
    fieldnames = ['candidate_id', 'job_id'] + cv_out_cols + job_out_cols + ['label']

    # 按 candidate_id 分组 matches（仅用于构造正负样本，不进入输出列）
    by_candidate = defaultdict(list)
    for m in match_rows:
        by_candidate[str(m['candidate_id'])].append(m)

    rng = random.Random(args.seed)
    output_rows = []
    stats = {
        'candidates': 0, 'positive': 0, 'negative': 0,
        'exact_cv': 0, 'fallback_cv': 0,
        'exact_job': 0, 'fallback_job': 0,
        'pool_min': None, 'pool_max': 0,
    }

    for cid in sorted(by_candidate.keys()):
        rows = by_candidate[cid]
        stats['candidates'] += 1

        # 正样本：candidate_rank == 1（若存在多条则取 final_score 最高）
        rank1 = [r for r in rows if str(r.get('candidate_rank', '')).strip() == '1']
        if not rank1:
            print(f'[跳过] {cid}: matches 中无 candidate_rank=1 记录')
            continue
        pos = max(rank1, key=lambda r: float(r.get('final_score', 0)))

        # 该 candidate 在 matches 中出现过的全部 job_id
        seen_jobs = {str(r['job_id']) for r in rows}
        # 负样本候选池：job 表中存在、且不在 seen_jobs 中的 job
        pool = [j for j in job_rows if str(j['job_id']) not in seen_jobs]
        if not pool:
            print(f'[跳过] {cid}: 无可用的不相关 job_id 构造负样本')
            continue
        pool_len = len(pool)
        stats['pool_min'] = pool_len if stats['pool_min'] is None else min(stats['pool_min'], pool_len)
        stats['pool_max'] = max(stats['pool_max'], pool_len)
        neg_job = rng.choice(pool)

        for is_pos, job_rec in ((1, job_map.get(str(pos['job_id']))), (0, neg_job)):
            cv_rec = cv_map.get(cid)
            if cv_rec is None:
                if args.strict:
                    raise ValueError(f'cv 表中找不到 candidate_id={cid}')
                cv_rec = cv_rows[(stats['candidates'] - 1) % len(cv_rows)]
                stats['fallback_cv'] += 1
            else:
                stats['exact_cv'] += 1

            if job_rec is None:
                if args.strict:
                    raise ValueError(f'job 表中找不到 job_id={pos["job_id"]}')
                job_rec = job_rows[(stats['positive'] + stats['negative']) % len(job_rows)]
                stats['fallback_job'] += 1
            else:
                stats['exact_job'] += 1

            row = {'candidate_id': cid, 'job_id': str(pos['job_id']) if is_pos else str(neg_job['job_id'])}
            for c, out_c in zip(CV_KEEP, cv_out_cols):
                row[out_c] = cv_rec.get(c, '')
            for c, out_c in zip(JOB_KEEP, job_out_cols):
                row[out_c] = job_rec.get(c, '')
            row['label'] = is_pos
            output_rows.append(row)
            if is_pos:
                stats['positive'] += 1
            else:
                stats['negative'] += 1

    with open(args.out, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f'生成完成: {args.out}')
    print(f'  行数: {len(output_rows)} | 列数: {len(fieldnames)} | 候选人数: {stats["candidates"]}')
    print(f'  正样本(label=1, rank=1): {stats["positive"]} | 负样本(label=0, 不相关job): {stats["negative"]}')
    print(f'  cv 精确命中: {stats["exact_cv"]}, 轮转占位: {stats["fallback_cv"]}')
    print(f'  job 精确命中: {stats["exact_job"]}, 轮转占位: {stats["fallback_job"]}')
    print(f'  负样本候选池大小: {stats["pool_min"]} ~ {stats["pool_max"]}')
    print(f'  列: {fieldnames}')
    if stats['fallback_job']:
        print('  提示: 当前为独立抽样的 10 条样例，正样本 job_id 不在 job-10.csv 中，'
              '故按序占位以便跑通流程；换成全量 CSV 时全部精确关联。')

#去掉两个字段中各个词的双引号
    src = "data.csv"
    dst = src.replace("data.csv", "data_clean.csv")

    df = pd.read_csv(src)
    for c in ["clean_skills_candidate", "clean_skills_job"]:
        df[c] = df[c].map(lambda s: ", ".join(json.loads(s)) if isinstance(s, str) else s)
    df.to_csv(dst, index=False, encoding="utf-8")

if __name__ == '__main__':
    main()
