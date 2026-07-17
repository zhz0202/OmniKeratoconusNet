import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


# ==========================================
# 0. 核心工具：Focal Loss 与 纯数字混淆矩阵
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Binary Clinical Confusion Matrix (Counts)')
    plt.ylabel('Ground Truth (真实诊断: 0=正常, 1=疾病)')
    plt.xlabel('Prediction (模型预测)')
    plt.tight_layout()
    plt.savefig('/home/user24/yxyuce/binary_confusion_matrix.png', dpi=300)


# ==========================================
# 1. 专属数据管道 (硬编码确切特征集)
# ==========================================
class CornealDataset(Dataset):
    def __init__(self, cat, cont, label):
        self.cat = torch.tensor(cat, dtype=torch.long)
        self.cont = torch.tensor(cont, dtype=torch.float32)
        self.label = torch.tensor(label, dtype=torch.long)

    def __len__(self): return len(self.label)

    def __getitem__(self, i): return self.cat[i], self.cont[i], self.label[i]


def prepare_data(path):
    print("正在加载和清洗专属二分类临床数据...")
    df = pd.read_excel(path, engine='openpyxl')

    # 1. 锁定标签列
    target = 'label'
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int)
    print(f"\n[数据分布]:\n{df[target].value_counts()}\n")

    # 2. 明确定义类别特征与需剔除的特征 (基于你提供的特征列表)
    cat_cols = ['eye', 'gender']
    exclude_cols = ['patient_code', target]  # patient_code 绝对不能参与训练

    # 3. 提取所有的连续物理参数特征
    cont_cols = [c for c in df.columns if c not in cat_cols + exclude_cols]

    print(f"[INFO] 锁定类别特征 (2个): {cat_cols}")
    print(f"[INFO] 锁定连续特征 ({len(cont_cols)}个): {cont_cols}")

    # --- 类别特征编码 ---
    for c in cat_cols:
        # 将缺失值转为 UNKNOWN, 并进行数字编码 (0, 1, 2...)
        df[c] = LabelEncoder().fit_transform(df[c].fillna('UNKNOWN').astype(str))

    # --- 连续特征处理 (强制转数字 -> 均值填补空缺 -> Z-score标准化) ---
    for c in cont_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        col_mean = df[c].mean()
        df[c] = df[c].fillna(0.0 if pd.isna(col_mean) else col_mean)

    if len(cont_cols) > 0:
        df[cont_cols] = StandardScaler().fit_transform(df[cont_cols])

    y = df[target].values
    X_cat = df[cat_cols].values if len(cat_cols) > 0 else np.zeros((len(df), 0))
    X_cont = df[cont_cols].values if len(cont_cols) > 0 else np.zeros((len(df), 0))

    # 组合后按 8:2 分层切分 (保证训练/测试集的 0/1 比例一致)
    X = np.hstack([X_cat, X_cont])
    xt, xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    num_cat = len(cat_cols)
    cat_dims = [len(df[c].unique()) for c in cat_cols]

    return (CornealDataset(xt[:, :num_cat], xt[:, num_cat:], yt),
            CornealDataset(xv[:, :num_cat], xv[:, num_cat:], yv),
            cat_dims, len(cont_cols), 2, yt)


# ==========================================
# 2. 增强型 Transformer 架构
# ==========================================
class TabTransformer(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls=2):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(d, 128) for d in cat_dims])
        self.proj = nn.Linear(1, 128)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 8, batch_first=True, dropout=0.1), 3)

        self.shortcut_proj = nn.Linear(len(cat_dims) + n_cont, 128)
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())

        self.cls = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_cls)
        )

    def forward(self, cat, cont):
        cat_embs = [e(cat[:, i]).unsqueeze(1) for i, e in enumerate(self.emb)]
        cont_embs = self.proj(cont.unsqueeze(-1))

        if len(cat_embs) > 0:
            x = torch.cat(cat_embs + [cont_embs], dim=1)
        else:
            x = cont_embs

        cls_out = self.enc(x).mean(dim=1)

        if cat.shape[1] > 0:
            raw_concat = torch.cat([cat.float(), cont], dim=1)
        else:
            raw_concat = cont

        shortcut_out = self.shortcut_proj(raw_concat)
        gate_weight = self.gate(torch.cat([cls_out, shortcut_out], dim=-1))
        fused_out = cls_out + gate_weight * shortcut_out

        return self.cls(fused_out)


# ==========================================
# 3. 自动化训练与尤登指数 (Youden) 评估
# ==========================================
def train_and_eval():
    data_path = "/home/user24/yxyucev1/data/clinical_data_and_labels.xlsx"
    train_ds, test_ds, cat_dims, n_cont, n_cls, y_train = prepare_data(data_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"========================================\n激活计算设备: {device}\n========================================")

    # 根据类别样本量自动分配惩罚权重对抗不平衡
    counts = np.bincount(y_train)
    weights = torch.tensor([len(y_train) / counts[0], len(y_train) / counts[1]], dtype=torch.float).to(device)

    model = TabTransformer(cat_dims, n_cont, n_cls).to(device)
    opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    crit = FocalLoss(alpha=weights)

    print("开始模型训练...")
    for ep in range(100):
        model.train()
        for xcat, xcont, y in DataLoader(train_ds, batch_size=128, shuffle=True):
            opt.zero_grad()
            crit(model(xcat.to(device), xcont.to(device)), y.to(device)).backward()
            opt.step()

    # ==========================================
    # 4. 论文级指标输出
    # ==========================================
    print("\n训练结束，正在寻找最优临床切点 (Cut-off)...")
    model.eval()
    all_targets, all_probs_class1 = [], []

    with torch.no_grad():
        for xcat, xcont, y in DataLoader(test_ds, batch_size=256):
            outputs = model(xcat.to(device), xcont.to(device))
            probs = F.softmax(outputs, dim=1)
            all_probs_class1.extend(probs[:, 1].cpu().numpy())
            all_targets.extend(y.numpy())

    all_targets = np.array(all_targets)
    all_probs_class1 = np.array(all_probs_class1)

    try:
        auc_score = roc_auc_score(all_targets, all_probs_class1)
    except ValueError:
        auc_score = float('nan')

    # 计算 ROC 并根据尤登指数寻找最佳判定阈值
    fpr, tpr, thresholds = roc_curve(all_targets, all_probs_class1)
    J = tpr - fpr
    best_idx = np.argmax(J)
    best_threshold = thresholds[best_idx]

    all_preds_adjusted = (all_probs_class1 >= best_threshold).astype(int)

    cm = confusion_matrix(all_targets, all_preds_adjusted)
    TN, FP, FN, TP = cm.ravel()

    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN)

    print("\n" + "=" * 50)
    print("      二分类性能评估报告 (经最优阈值校准)")
    print("=" * 50)
    print(f"最优预警阈值 (Cut-off): {best_threshold:.4f}")
    print("-" * 50)
    print(f"整体准确率 (Accuracy) : {accuracy * 100:.2f}%")
    print(f"特异性 (Specificity)  : {specificity * 100:.2f}%  <- 排查正常人的能力")
    print(f"灵敏度 (Sensitivity)  : {sensitivity * 100:.2f}%  <- 发现患病者的能力")
    print(f"曲线下面积 (AUC)      : {auc_score:.4f}")
    print("=" * 50)

    class_names = ['0 (Normal)', '1 (Disease)']
    plot_confusion_matrix(all_targets, all_preds_adjusted, class_names)
    print("\n[INFO] 论文级整数混淆矩阵已保存至: /home/user24/yxyuce/binary_confusion_matrix.png")


if __name__ == "__main__":
    train_and_eval()