import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ==========================================
# 0. 全局配置与特征对齐字典 (Feature Alignment)
# ==========================================
# 数据集路径 (请确保路径正确)
PATH_DATASET_B_3CLASS = "/home/user24/yxyucev1/data/BASE DE DATOS DIAGNOSTICO PRECOZ ALMERIA FINAL UTIL.xlsx"
PATH_DATASET_A_2CLASS = "/home/user24/yxyucev1/data/clinical_data_and_labels.xlsx"
SAVE_MODEL_PATH = "/home/user24/yxyuce/teacher_tab_transformer.pth"
SAVE_CSV_PATH = "/home/user24/yxyuce/dataset_A_pseudo_labeled.csv"

# 【核心】：特征翻译字典。把三分类的列名映射为二分类的统一列名
FEATURE_MAP_B_TO_A = {
    'Ojo': 'eye',
    'Sexo': 'gender',
    'KMAX': 'kmax_value_D',
    'ECMin': 'pachy_thinnest_um',
    'X ECMin': 'pachy_thinnest_x',
    'Y ECMin': 'pachy_thinnest_y',
    'Q_front': 'asphericity_anterior',
    'Q_back': 'asphericity_posterior'
}

# 我们只用两个数据集都有的【特征交集】来训练和预测
CAT_COLS = ['eye', 'gender']
CONT_COLS = ['kmax_value_D', 'pachy_thinnest_um', 'pachy_thinnest_x', 'pachy_thinnest_y', 'asphericity_anterior',
             'asphericity_posterior']


# ==========================================
# 1. 深度学习组件：模型与损失函数
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


class CornealDataset(Dataset):
    def __init__(self, cat, cont, label):
        self.cat = torch.tensor(cat, dtype=torch.long)
        self.cont = torch.tensor(cont, dtype=torch.float32)
        self.label = torch.tensor(label, dtype=torch.long)

    def __len__(self): return len(self.label)

    def __getitem__(self, i): return self.cat[i], self.cont[i], self.label[i]


class TabTransformer(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls=3):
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

        x = torch.cat(cat_embs + [cont_embs], dim=1) if len(cat_embs) > 0 else cont_embs
        cls_out = self.enc(x).mean(dim=1)

        raw_concat = torch.cat([cat.float(), cont], dim=1) if cat.shape[1] > 0 else cont
        shortcut_out = self.shortcut_proj(raw_concat)
        gate_weight = self.gate(torch.cat([cls_out, shortcut_out], dim=-1))

        return self.cls(cls_out + gate_weight * shortcut_out)


# ==========================================
# 2. 阶段一：训练三分类 Teacher 模型
# ==========================================
def train_teacher_model(device):
    print("\n" + "=" * 50)
    print(" 🚀 STAGE 1: 训练三分类 Teacher 模型 (特征交集)")
    print("=" * 50)

    # 读取 Dataset B (Almeria 三分类)
    df_b = pd.read_excel(PATH_DATASET_B_3CLASS, engine='openpyxl')

    # 特征重命名对齐
    df_b = df_b.rename(columns=FEATURE_MAP_B_TO_A)

    # 标签映射
    mapping = {'NORMAL': 0, 'QCS/QCFF': 1, 'QC 1': 2, 'QC 2': 2, 'QC 3': 2, 'QC 4': 2}
    df_b['label'] = df_b['Grado QC'].astype(str).str.strip().map(mapping)
    df_b = df_b.dropna(subset=['label'] + CAT_COLS + CONT_COLS).copy()
    df_b['label'] = df_b['label'].astype(int)

    print(f"[数据分布] Dataset B 训练样本数: {len(df_b)}")

    # 特征编码与标准化
    for c in CAT_COLS:
        df_b[c] = LabelEncoder().fit_transform(df_b[c].astype(str))
    for c in CONT_COLS:
        df_b[c] = pd.to_numeric(df_b[c], errors='coerce').fillna(df_b[c].mean())
    df_b[CONT_COLS] = StandardScaler().fit_transform(df_b[CONT_COLS])

    cat_dims = [len(df_b[c].unique()) for c in CAT_COLS]

    # 构建 DataLoader
    ds = CornealDataset(df_b[CAT_COLS].values, df_b[CONT_COLS].values, df_b['label'].values)
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    # 初始化模型
    model = TabTransformer(cat_dims, len(CONT_COLS), n_cls=3).to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 类别平衡权重
    counts = np.bincount(df_b['label'].values)
    weights = torch.tensor([len(df_b) / c for c in counts], dtype=torch.float).to(device)
    crit = FocalLoss(alpha=weights)

    model.train()
    epochs = 40  # 蒸馏模型只需学到核心物理逻辑即可
    for ep in range(epochs):
        total_loss = 0
        for cat, cont, y in loader:
            opt.zero_grad()
            loss = crit(model(cat.to(device), cont.to(device)), y.to(device))
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if (ep + 1) % 10 == 0:
            print(f"Epoch [{ep + 1}/{epochs}] Loss: {total_loss / len(loader):.4f}")

    torch.save(model.state_dict(), SAVE_MODEL_PATH)
    print(f"✅ Teacher 模型已保存至: {SAVE_MODEL_PATH}")
    return cat_dims


# ==========================================
# 3. 阶段二：使用 Teacher 给二分类数据打伪标签
# ==========================================
def generate_pseudo_labels(device, cat_dims):
    print("\n" + "=" * 50)
    print(" 🚀 STAGE 2: 跨队列知识蒸馏 (打潜伏期伪标签)")
    print("=" * 50)

    # 读取 Dataset A (临床二分类)
    df_a = pd.read_excel(PATH_DATASET_A_2CLASS, engine='openpyxl')
    df_clean = df_a.dropna(subset=['label'] + CAT_COLS + CONT_COLS).copy()

    # 特征编码与标准化 (使用 A 自身的数据分布进行 Scaler，更贴合实际)
    for c in CAT_COLS:
        df_clean[c] = LabelEncoder().fit_transform(df_clean[c].astype(str))
    for c in CONT_COLS:
        df_clean[c] = pd.to_numeric(df_clean[c], errors='coerce').fillna(df_clean[c].mean())
    df_clean[CONT_COLS] = StandardScaler().fit_transform(df_clean[CONT_COLS])

    cat_tensor = torch.tensor(df_clean[CAT_COLS].values, dtype=torch.long).to(device)
    cont_tensor = torch.tensor(df_clean[CONT_COLS].values, dtype=torch.float32).to(device)
    original_labels = df_clean['label'].astype(int).values

    # 加载 Teacher 大脑
    model = TabTransformer(cat_dims, len(CONT_COLS), n_cls=3).to(device)
    model.load_state_dict(torch.load(SAVE_MODEL_PATH))
    model.eval()

    new_pseudo_labels = []
    found_latent_count = 0

    # 核心：潜伏期判定阈值 (信息熵判定)
    LATENT_THRESHOLD = 0.40

    with torch.no_grad():
        outputs = model(cat_tensor, cont_tensor)
        probs = F.softmax(outputs, dim=1).cpu().numpy()

    for i in range(len(original_labels)):
        orig_label = original_labels[i]
        p_normal, p_latent, p_severe = probs[i]

        if orig_label == 1:
            # 原本是患病的，直接归入严重期 (2)
            new_pseudo_labels.append(2)
        elif orig_label == 0:
            # 原本被误标为正常 (0) 的，审查其潜伏期概率
            if p_latent >= LATENT_THRESHOLD and p_latent > p_severe:
                new_pseudo_labels.append(1)  # 发现潜伏期！
                found_latent_count += 1
            else:
                new_pseudo_labels.append(0)  # 真·健康人

    # 把新标签加回原始的 DataFrame 中 (保留完整的病历号等信息)
    df_result = df_a.loc[df_clean.index].copy()
    df_result['pseudo_label_3class'] = new_pseudo_labels

    df_result.to_csv(SAVE_CSV_PATH, index=False)

    print(
        f"🎉 成功在 {len(df_result[df_result['label'] == 0])} 个健康样本中，挖掘出 {found_latent_count} 个隐藏的【潜伏期】患者！")
    print(f"最终精细化数据分布:\n{df_result['pseudo_label_3class'].value_counts().sort_index()}")
    print(f"✅ 神仙数据集已保存至: {SAVE_CSV_PATH}")
    print("\n>>> NEXT STEP: 准备好图像文件夹，我们即将开启跨模态双流网络训练！ <<<")


# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"激活设备: {device}")

    # 执行 Pipeline
    cat_dims = train_teacher_model(device)
    generate_pseudo_labels(device, cat_dims)