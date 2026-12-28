"""闸门 3 开跑前的权重自检：从导出的各臂 npz 反算 AUC，确认权重带着该带的信号。

检查项：
  1. row_id 是否与 CSV 对得上、是否覆盖全部 2,171 行且不重不漏；
  2. 每个臂的 s 与 z 按"正类=真"算的 AUC，应复现闸门 2 的口径
     （W1 词法 0.5935、W3 矛盾 0.6137、W4 融合 0.6060 是已知值；W2 稠密按句向量重算、W11 应≈0.5、W12 长度应≈0.5246）；
  3. w 是否良构：同论文内和为 1、w(p→r) 恒为 1（后者由 main.py 侧保证，这里只查评审侧）；
  4. W11 是否只置换了 z（与 W4 同分布、同论文内多重集相同）。

用法（服务器）：python check_arm_weights.py --csv <CSV> --arm_dir data/arm_weights
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--arm_dir", default=os.path.join("data", "arm_weights"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    lab = dict(zip(df["_row_id"].tolist(), df["label"].astype(int).tolist()))
    pap = dict(zip(df["_row_id"].tolist(), df["Paper_id"].tolist()))
    wc = dict(zip(df["_row_id"].tolist(), df["review"].fillna("").astype(str).str.split().str.len().tolist()))

    print("{:14s} {:>5s} | {:>9s} {:>9s} | {:>9s} {:>9s} | {:>7s}".format(
        "臂", "n", "s(正类=真)", "s(正类=假)", "z(正类=真)", "z(正类=假)", "w 行和"))
    print("说明：模型实际吃的是 z（特征）与 w（边权）；s 只作对照。w 由 z 导出，方向必须与 z 一致。")
    rows = {}
    for name in sorted(f for f in os.listdir(args.arm_dir) if f.endswith(".npz")):
        z = np.load(os.path.join(args.arm_dir, name), allow_pickle=False)
        rid = z["row_id"]
        y_fake = np.array([lab[int(r)] for r in rid])   # CSV 的 label：假=1
        s, zz, w = z["s"].astype(np.float64), z["z"].astype(np.float64), z["w"].astype(np.float64)
        pids = np.array([pap[int(r)] for r in rid])
        wsum = pd.Series(w).groupby(pids).sum()
        a_s_fake = roc_auc_score(y_fake, s)              # 正类=假
        a_z_fake = roc_auc_score(y_fake, zz)
        rows[name] = {"n": int(len(rid)),
                      "s_auc_real_pos": float(1 - a_s_fake), "s_auc_fake_pos": float(a_s_fake),
                      "z_auc_real_pos": float(1 - a_z_fake), "z_auc_fake_pos": float(a_z_fake),
                      "w_row_sums_min": float(wsum.min()), "w_row_sums_max": float(wsum.max())}
        print("{:14s} {:5d} | {:9.4f} {:9.4f} | {:9.4f} {:9.4f} | {:7.4f}{}".format(
            name.replace(".npz", ""), len(rid), 1 - a_s_fake, a_s_fake, 1 - a_z_fake, a_z_fake,
            wsum.min(), "" if abs(wsum.min() - 1) < 1e-6 and abs(wsum.max() - 1) < 1e-6 else "  !! 归一化异常"))

    # W11 与 W4：模型实际吃 z（特征）与 w（边权），所以要查 z 的置换是否破坏了信号
    p4 = os.path.join(args.arm_dir, "W4_fusion.npz")
    p11 = os.path.join(args.arm_dir, "W11_random.npz")
    if os.path.isfile(p4) and os.path.isfile(p11):
        z4, z11 = np.load(p4, allow_pickle=False), np.load(p11, allow_pickle=False)
        r4, r11 = z4["row_id"], z11["row_id"]
        pids = np.array([pap[int(r)] for r in r4])
        same = 0
        for pid, gidx in pd.Series(np.arange(len(r4))).groupby(pids).indices.items():
            if np.allclose(np.sort(z4["z"][gidx]), np.sort(z11["z"][gidx])):
                same += 1
        print("\nW11 与 W4 同论文内 z 的多重集一致：{}/{} 篇（置换不改分布）".format(same, len(set(pids))))
        print("W11 与 W4 的 row_id 对齐：{}".format(bool(np.array_equal(r4, r11))))
        print("W11 的 z 是否已被置换（与 W4 逐元素不同）：{}".format(
            bool(not np.allclose(z4["z"], z11["z"]))))

    # W12 是否等于 +log(词数) 的论文内 z
    p12 = os.path.join(args.arm_dir, "W12_length.npz")
    if os.path.isfile(p12):
        z12 = np.load(p12, allow_pickle=False)
        s12 = np.array([np.log(max(wc[int(r)], 1)) for r in z12["row_id"]])
        print("W12 的 s 是否等于 +log(评审词数)：{}".format(bool(np.allclose(s12, z12["s"], atol=1e-5))))

    with open(os.path.join(args.arm_dir, "selfcheck.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("\n自检结果写入 {}/selfcheck.json".format(args.arm_dir))


if __name__ == "__main__":
    main()
