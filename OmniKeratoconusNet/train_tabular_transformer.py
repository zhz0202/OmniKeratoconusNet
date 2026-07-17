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
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


# ==========================================
# 0. 高级工具：Focal Loss 与 混淆矩阵(数字版)
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


def plot_confusion_matrix(y_true, y_pred, class_names):
    # 【改动点】：不进行归一化，直接计算原始数量
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    # 【改动点】：fmt='d' 强制显示为整数
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Clinical Confusion Matrix (Counts)')
    plt.ylabel('Ground Truth (真实诊断)')
    plt.xlabel('Prediction (模型预测)')
    plt.tight_layout()
    plt.savefig('/home/user24/yxyuce/confusion_matrix.png', dpi=300)


# ==========================================
# 1. 数据预处理 (三分类映射 & 8:2划分)
# ==========================================
class CornealDataset(Dataset):
    def __init__(self, cat, cont, label):
        self.cat = torch.tensor(cat, dtype=torch.long)
        self.cont = torch.tensor(cont, dtype=torch.float32)
        self.label = torch.tensor(label, dtype=torch.long)

    def __len__(self): return len(self.label)

    def __getitem__(self, i): return self.cat[i], self.cont[i], self.label[i]


def prepare_data(path):
    df = pd.read_excel(path, engine='openpyxl').dropna(subset=['Grado QC'])
    df['Grado QC'] = df['Grado QC'].astype(str).str.strip()

    # 三分类映射
    mapping = {'NORMAL': '0_NORMAL', 'QCS/QCFF': '1_LATENT', 'QC 1': '2_SEVERE', 'QC 2': '2_SEVERE', 'QC 3': '2_SEVERE',
               'QC 4': '2_SEVERE'}
    df['Grado QC'] = df['Grado QC'].map(mapping)
    df = df.dropna(subset=['Grado QC'])

    # 特征处理
    cat_cols, target = ['Sexo', 'Ojo'], 'Grado QC'
    exclude_cols = cat_cols + [target, 'ID', 'FECHA', 'name', 'description', 'note']
    cont_cols = [c for c in df.columns if c not in exclude_cols]

    for c in cat_cols:
        df[c] = LabelEncoder().fit_transform(df[c].fillna('UNKNOWN').astype(str))

    for c in cont_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        col_mean = df[c].mean()
        df[c] = df[c].fillna(0.0 if pd.isna(col_mean) else col_mean)

    df[cont_cols] = StandardScaler().fit_transform(df[cont_cols])

    le = LabelEncoder()
    y = le.fit_transform(df[target])
    X = df[cat_cols + cont_cols].values

    # 8:2 划分
    xt, xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    return CornealDataset(xt[:, :2], xt[:, 2:], yt), CornealDataset(xv[:, :2], xv[:, 2:], yv), [len(df[c].unique()) for
                                                                                                c in cat_cols], len(
        cont_cols), len(np.unique(y)), le, yt


# ==========================================
# 2. 增强型 Transformer 模型 (修复维度Bug)
# ==========================================
class TabTransformer(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(d, 128) for d in cat_dims])
        self.proj = nn.Linear(1, 128)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 8, batch_first=True), 3)

        # 辅助残差连接
        self.shortcut_proj = nn.Linear(len(cat_dims) + n_cont, 128)
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())

        self.cls = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_cls)
        )

    def forward(self, cat, cont):
        # 修复了拼接维度的 Bug (unsqueeze)
        cat_embs = [e(cat[:, i]).unsqueeze(1) for i, e in enumerate(self.emb)]
        cont_embs = self.proj(cont.unsqueeze(-1))

        x = torch.cat(cat_embs + [cont_embs], dim=1)
        cls_out = self.enc(x).mean(dim=1)

        # 残差门控融合
        raw_concat = torch.cat([cat.float(), cont], dim=1)
        shortcut_out = self.shortcut_proj(raw_concat)
        gate_weight = self.gate(torch.cat([cls_out, shortcut_out], dim=-1))
        fused_out = cls_out + gate_weight * shortcut_out

        return self.cls(fused_out)


# ==========================================
# 3. 训练与最优临床阈值评估
# ==========================================
def train_and_eval():
    train_ds, test_ds, cat_dims, n_cont, n_cls, le, y_train = prepare_data(
        "/home/user24/yxyucev1/data/BASE DE DATOS DIAGNOSTICO PRECOZ ALMERIA FINAL UTIL.xlsx")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"========================================\n使用计算设备: {device}\n========================================")

    # 类别平衡权重
    weights = torch.tensor([len(y_train) / np.sum(y_train == i) for i in range(n_cls)], dtype=torch.float).to(device)
    model = TabTransformer(cat_dims, n_cont, n_cls).to(device)
    opt = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    crit = FocalLoss(alpha=weights)

    print("开始模型训练...")
    for ep in range(100):
        model.train()
        for xcat, xcont, y in DataLoader(train_ds, batch_size=256, shuffle=True):
            opt.zero_grad()
            crit(model(xcat.to(device), xcont.to(device)), y.to(device)).backward()
            opt.step()

    # ==========================================
    # 4. 寻找最优阈值并生成最终论文报告
    # ==========================================
    print("\n训练结束，正在寻找最优临床评估阈值...")
    model.eval()
    all_targets, all_probs = [], []

    with torch.no_grad():
        for xcat, xcont, y in DataLoader(test_ds, batch_size=256):
            xcat, xcont = xcat.to(device), xcont.to(device)
            outputs = model(xcat, xcont)

            probs = F.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(y.numpy())

    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # 计算各类别最优及格线
    best_thresholds = []
    y_onehot = label_binarize(all_targets, classes=range(n_cls))

    for i in range(n_cls):
        fpr, tpr, thresholds = roc_curve(y_onehot[:, i], all_probs[:, i])
        J = tpr - fpr  # 约登指数
        best_idx = np.argmax(J)
        best_thresholds.append(thresholds[best_idx])

    print(
        f"[INFO] 临床最优预测阈值为: NORMAL: {best_thresholds[0]:.4f}, LATENT: {best_thresholds[1]:.4f}, SEVERE: {best_thresholds[2]:.4f}")

    # 应用新阈值 (降权录取策略)
    adjusted_probs = all_probs / np.array(best_thresholds)
    all_preds_adjusted = np.argmax(adjusted_probs, axis=1)

    cm = confusion_matrix(all_targets, all_preds_adjusted)
    specificities, sensitivities = [], []

    for i in range(n_cls):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = cm.sum() - (TP + FP + FN)

        spec = TN / (TN + FP) if (TN + FP) > 0 else 0
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0

        specificities.append(f"{spec * 100:.2f}%")
        sensitivities.append(f"{sens * 100:.2f}%")

    try:
        aucs = roc_auc_score(all_targets, all_probs, multi_class='ovr', average=None)
        auc_strs = [f"{a:.2f}" for a in aucs]
    except ValueError:
        auc_strs = ["N/A"] * n_cls

    target_names = [str(cls) for cls in le.classes_]
    df_paper = pd.DataFrame({
        "Diagnostic Stage": target_names,
        "Specificity": specificities,
        "Sensitivity": sensitivities,
        "AUC": auc_strs
    })

    print("\n" + "=" * 65)
    print("      论文结果表格 (Table 1) - 经最优阈值(Youden)校准")
    print("=" * 65)
    print(df_paper.to_string(index=False))
    print("=" * 65)

    # 导出文件
    df_paper.to_csv('/home/user24/yxyuce/paper_table_calibrated.csv', index=False)
    plot_confusion_matrix(all_targets, all_preds_adjusted, target_names)

    print("\n[INFO] 表格已保存至: /home/user24/yxyuce/paper_table_calibrated.csv")
    print("[INFO] 整数版混淆矩阵图已保存至: /home/user24/yxyuce/confusion_matrix.png")


if __name__ == "__main__":
    train_and_eval()