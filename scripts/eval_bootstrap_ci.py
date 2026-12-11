# -*- coding: utf-8 -*-
"""
eval_bootstrap_ci.py —— 从「逐题 rank」重算检索指标，并给出 95% 置信区间
用法:
    python scripts/eval_bootstrap_ci.py [rerank_isolation.json] [--k 5] [--n 20000] [--seed 20261211]
为什么需要它:
    26 题的 MRR@5=0.9744 到底是真的稳，还是「运气好抽到了这批题」？点估计回答不了，
    必须给区间。做法是配对 bootstrap：有放回地重抽「题目」（不是重抽模型输出），
    每次重抽都重算一遍指标，10000 次后取 2.5% / 97.5% 分位。
    配对是关键：A 臂与 C 臂必须用同一批重抽的题目，否则差值的方差会被算错。
"""
import io, json, math, random, argparse, os, sys


def mrr_at_k(ranks, k):
    """单相关文档：命中第 r 名记 1/r，r>k 记 0（r<=0 视为未召回）。"""
    return sum((1.0 / r if 0 < r <= k else 0.0) for r in ranks) / len(ranks)


def recall_at_k(ranks, k):
    return sum(1.0 for r in ranks if 0 < r <= k) / len(ranks)


def ndcg_at_k(ranks, k):
    """单相关文档、位置折损 1/log2(r+1)，IDCG=1。"""
    return sum((1.0 / math.log2(r + 1) if 0 < r <= k else 0.0) for r in ranks) / len(ranks)


def wilson(hits, n, z=1.96):
    """比例的 Wilson 区间：bootstrap 的解析对照，两种方法对得上才敢报。"""
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def boot_paired(a, c, k, n_iter, seed):
    """同一批重抽题目同时算 A/C 两臂 -> 点值与差值的分位区间。"""
    rng = random.Random(seed)
    m = len(a)
    mA, mC, dM, rA, rC, dR = [], [], [], [], [], []
    for _ in range(n_iter):
        idx = [rng.randrange(m) for _ in range(m)]
        va = [a[i] for i in idx]
        vc = [c[i] for i in idx]
        xa, xc = mrr_at_k(va, k), mrr_at_k(vc, k)
        ya, yc = recall_at_k(va, k), recall_at_k(vc, k)
        mA.append(xa); mC.append(xc); dM.append(xc - xa)
        rA.append(ya); rC.append(yc); dR.append(yc - ya)
    def q(xs, p):
        s = sorted(xs); i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
        return s[i]
    return {
        "mrr_A": [q(mA, .025), q(mA, .5), q(mA, .975)],
        "mrr_C": [q(mC, .025), q(mC, .5), q(mC, .975)],
        "mrr_delta": [q(dM, .025), q(dM, .5), q(dM, .975)],
        "recall_A": [q(rA, .025), q(rA, .5), q(rA, .975)],
        "recall_C": [q(rC, .025), q(rC, .5), q(rC, .975)],
        "recall_delta": [q(dR, .025), q(dR, .5), q(dR, .975)],
        "p_delta_le_0": sum(1 for x in dM if x <= 0) / len(dM),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="?", default="rerank_isolation.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not os.path.exists(args.json):
        print("找不到 " + args.json + "（评测原始结果，不在公开仓库里）；用 --json 指定路径")
        sys.exit(2)

    d = json.load(io.open(args.json, encoding="utf-8"))
    pq = d["per_question"]
    names = list(pq.keys())
    va = [pq[n]["vec_rank"] for n in names]
    vc = [pq[n]["rerank_rank"] for n in names]
    m = len(names)
    k = args.k

    # 1) 点估计：先证明脚本与原始 JSON 里的数字一致（不是换个算法重算一遍）
    stored = d["rows"]["A 向量top5 不精排"], d["rows"]["C 向量top20 精排"]
    pt = {
        "mrr_vec": mrr_at_k(va, k), "mrr_rerank": mrr_at_k(vc, k),
        "recall_vec": recall_at_k(va, k), "recall_rerank": recall_at_k(vc, k),
        "ndcg_vec": ndcg_at_k(va, k), "ndcg_rerank": ndcg_at_k(vc, k),
    }
    print("n=%d 题, k=%d, bootstrap 次数=%d, seed=%d" % (m, k, args.n, args.seed))
    print("--- 点估计复核（脚本 vs 原 JSON 存储值；存储值只有 @5 口径，k=5 时三者应逐位相同）---")
    print("  MRR@%d   脚本 vec=%.6f  rerank=%.6f | 存储 %.6f / %.6f" % (k, pt["mrr_vec"], pt["mrr_rerank"], stored[0]["mrr5"], stored[1]["mrr5"]))
    print("  Recall@%d 脚本 vec=%.6f  rerank=%.6f | 存储 %.6f / %.6f" % (k, pt["recall_vec"], pt["recall_rerank"], stored[0]["recall5"], stored[1]["recall5"]))
    print("  nDCG@%d  脚本 vec=%.6f  rerank=%.6f | 存储 %.6f / %.6f" % (k, pt["ndcg_vec"], pt["ndcg_rerank"], stored[0]["ndcg5"], stored[1]["ndcg5"]))
    num = sum((1.0 / r if 0 < r <= k else 0.0) for r in va)
    print("  MRR@%d 分子逐项和 = %.4f，/ %d = %.4f（手算台）" % (k, num, m, num / m))

    # 2) McNemar 精确检验（配对名义检验，与 bootstrap 互补）
    better = sum(1 for a, c in zip(va, vc) if a > c)
    worse = sum(1 for a, c in zip(va, vc) if a < c)
    # 原假设下不一致对里「变坏」的数量 ~ Bin(b+c, 0.5)，双侧精确 p = 2 * P(X <= min(b,c))
    if better + worse:
        lo = min(better, worse); tot = better + worse
        tail = sum(math.comb(tot, i) for i in range(0, lo + 1)) / (2.0 ** tot)
        p_mcn = min(1.0, 2.0 * tail)
    else:
        p_mcn = 1.0
    print("--- McNemar 精确二项 ---")
    print("  变好 %d / 变坏 %d / 平局 %d  ->  b+c=%d, 双侧精确 p=%.7f (存储 %s)" % (better, worse, m - better - worse, better + worse, p_mcn, d.get("p")))

    # 3) 置信区间
    bs = boot_paired(va, vc, k, args.n, args.seed)
    hitsA = sum(1 for r in va if 0 < r <= k); hitsC = sum(1 for r in vc if 0 < r <= k)
    wA, wC = wilson(hitsA, m), wilson(hitsC, m)
    print("--- 95%% 置信区间（配对 bootstrap, n=%d）---" % args.n)
    print("  MRR@%d    vec    = %.4f  [%.4f, %.4f]" % (k, pt["mrr_vec"], bs["mrr_A"][0], bs["mrr_A"][2]))
    print("  MRR@%d    rerank = %.4f  [%.4f, %.4f]" % (k, pt["mrr_rerank"], bs["mrr_C"][0], bs["mrr_C"][2]))
    print("  差值 MRR  Δ      = %+.4f  [%.4f, %.4f]  区间含0? %s   P(Δ<=0)=%.4f" % (
        pt["mrr_rerank"] - pt["mrr_vec"], bs["mrr_delta"][0], bs["mrr_delta"][2],
        "是" if bs["mrr_delta"][0] <= 0 <= bs["mrr_delta"][2] else "否", bs["p_delta_le_0"]))
    print("  Recall@%d vec    = %.4f  [%.4f, %.4f]" % (k, pt["recall_vec"], bs["recall_A"][0], bs["recall_A"][2]))
    print("  Recall@%d rerank = %.4f  [%.4f, %.4f]" % (k, pt["recall_rerank"], bs["recall_C"][0], bs["recall_C"][2]))
    print("  Recall@%d 差值   = %+.4f  [%.4f, %.4f]" % (k, pt["recall_rerank"] - pt["recall_vec"], bs["recall_delta"][0], bs["recall_delta"][2]))
    print("--- Wilson 解析区间对照（Recall@%d, n=%d）---" % (k, m))
    print("  vec    命中 %2d/%d = %.4f  Wilson [%.4f, %.4f]  vs bootstrap [%.4f, %.4f]" % (hitsA, m, hitsA / m, wA[0], wA[1], bs["recall_A"][0], bs["recall_A"][2]))
    print("  rerank 命中 %2d/%d = %.4f  Wilson [%.4f, %.4f]  vs bootstrap [%.4f, %.4f]" % (hitsC, m, hitsC / m, wC[0], wC[1], bs["recall_C"][0], bs["recall_C"][2]))

    # 4) 排名分布（面试里最能说明「精排到底修了什么」的一张表）
    def dist(ranks):
        out = {}
        for r in ranks:
            key = "miss" if r <= 0 else ("1" if r == 1 else ("2-5" if r <= 5 else ("6-10" if r <= 10 else "11-20")))
            out[key] = out.get(key, 0) + 1
        return out
    print("--- rank 分布 ---")
    print("  vec    :", dist(va))
    print("  rerank :", dist(vc))

    res = {"n": m, "k": k, "bootstrap_iters": args.n, "seed": args.seed,
           "point": pt, "mcnemar": {"better": better, "worse": worse, "p": p_mcn},
           "bootstrap": bs, "wilson": {"vec": wA, "rerank": wC},
           "dist": {"vec": dist(va), "rerank": dist(vc)}}
    if args.out:
        io.open(args.out, "w", encoding="utf-8", newline="\n").write(json.dumps(res, ensure_ascii=False, indent=2))
        print("已写出 " + args.out)


if __name__ == "__main__":
    main()
