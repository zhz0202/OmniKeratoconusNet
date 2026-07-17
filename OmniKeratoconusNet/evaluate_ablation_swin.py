import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import timm
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 0. 路径配置
# ==========================================
CSV_PATH = "/home/user24/yxyuce/dataset_A_pseudo_labeled.csv"
IMG_ROOT_DIR = "/home/user24/yxyucev1/data/ORBSCAN_Dataset"
# ★ 指向全新的 Swin 权重文件
MODEL_PATH = "/home/user24/yxyuce/omni_keratoconus_net_swin.pth"

CAT_COLS = ['eye', 'gender']
CONT_COLS = ['kmax_value_D', 'pachy_thinnest_um', 'pachy_thinnest_x', 'pachy_thinnest_y', 'asphericity_anterior',
             'asphericity_posterior']


# ==========================================
# 1. 完美复刻 Swin 双流架构 (测试版)
# ==========================================
class OmniKeratoconusNet(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls=3, feat_dim=128):
        super().__init__()
        # 测试阶段不需要下载预训练权重，直接从我们保存的 pth 里加载
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=0)
        self.img_proj = nn.Sequential(
            nn.Linear(768, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.tab_emb = nn.ModuleList([nn.Embedding(d, 128) for d in cat_dims])
        self.tab_proj = nn.Linear(1, 128)
        self.tab_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 8, batch_first=True), 3)
        self.tab_fc = nn.Linear(128, feat_dim)

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_cls)
        )

    def forward_tab(self, cat, cont):
        cat_embs = [e(cat[:, i]).unsqueeze(1) for i, e in enumerate(self.tab_emb)]
        cont_embs = self.tab_proj(cont.unsqueeze(-1))
        x = torch.cat(cat_embs + [cont_embs], dim=1) if len(cat_embs) > 0 else cont_embs
        tab_out = self.tab_enc(x).mean(dim=1)
        return self.tab_fc(tab_out)

    def forward(self, img, tab_cat, tab_cont, mode='full'):
        raw_img_feat = self.swin(img)
        img_feat = self.img_proj(raw_img_feat)
        tab_feat = self.forward_tab(tab_cat, tab_cont)

        # 极简模式切换 (精确阻断特征)
        if mode == 'img_only':
            tab_feat = torch.zeros_like(tab_feat)
        elif mode == 'tab_only':
            img_feat = torch.zeros_like(img_feat)

        fused_feat = torch.cat([img_feat, tab_feat], dim=1)
        return self.classifier(fused_feat)


# ==========================================
# 2. 数据加载与测试流程 (复用极简匹配逻辑)
# ==========================================
class MultiModalDataset(Dataset):
    def __init__(self, df, img_root_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_root_dir = img_root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        cat_feat = torch.tensor(row[CAT_COLS].astype(int).values, dtype=torch.long)
        cont_feat = torch.tensor(row[CONT_COLS].astype(float).values, dtype=torch.float32)
        label = torch.tensor(int(row['pseudo_label_3class']), dtype=torch.long)

        p_code = row['raw_patient_code']
        eye = row['raw_eye']
        folder_path = os.path.join(self.img_root_dir, p_code, eye)
        img_tensor = torch.zeros((3, 224, 224), dtype=torch.float32)

        if os.path.exists(folder_path):
            target_name = f"{p_code}_{eye}_Pachymetry.png"
            img_path = os.path.join(folder_path, target_name)
            if not os.path.exists(img_path):
                imgs = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg'))]
                img_path = os.path.join(folder_path, imgs[0]) if imgs else None
            if img_path and os.path.exists(img_path):
                try:
                    img_tensor = self.transform(Image.open(img_path).convert('RGB'))
                except:
                    pass

        return img_tensor, cat_feat, cont_feat, label


def get_test_loader():
    df = pd.read_csv(CSV_PATH)
    df['raw_patient_code'] = df['patient_code'].astype(str).str.strip()
    df['raw_eye'] = df['eye'].astype(str).str.strip()

    for c in CAT_COLS: df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    for c in CONT_COLS: df[c] = pd.to_numeric(df[c], errors='coerce').fillna(df[c].mean())
    df[CONT_COLS] = StandardScaler().fit_transform(df[CONT_COLS])

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    _, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['pseudo_label_3class'])
    cat_dims = [len(df[c].unique()) for c in CAT_COLS]

    return DataLoader(MultiModalDataset(df_test, IMG_ROOT_DIR, transform), batch_size=32, shuffle=False), cat_dims


def evaluate_mode(model, loader, device, mode='full'):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for img, cat, cont, label in loader:
            img, cat, cont = img.to(device), cat.to(device), cont.to(device)
            outputs = model(img, cat, cont, mode=mode)
            probs = torch.softmax(outputs, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except ValueError:
        auc = 0.0
    return acc, auc


def main():
    print("🚀 正在加载独立测试集验证 Swin Transformer 性能...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader, cat_dims = get_test_loader()

    model = OmniKeratoconusNet(cat_dims, len(CONT_COLS)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    print("\n⏳ 正在测试: 场景1 - 全模态 (Swin 图像 + 表格) ...")
    acc_full, auc_full = evaluate_mode(model, loader, device, mode='full')

    print("⏳ 正在测试: 场景2 - 单模态 (仅 Swin 图像) ...")
    acc_img, auc_img = evaluate_mode(model, loader, device, mode='img_only')

    print("⏳ 正在测试: 场景3 - 单模态 (仅物理参数) ...")
    acc_tab, auc_tab = evaluate_mode(model, loader, device, mode='tab_only')

    print("\n" + "=" * 55)
    print(" 📊 Table 2: Modality Ablation Study (Swin Backbone)")
    print("=" * 55)
    print(f"{'Input Modality':<25} | {'Accuracy':<10} | {'Macro-AUC':<10}")
    print("-" * 55)
    print(f"{'Swin Vision-Only':<25} | {acc_img * 100:>6.2f}%   | {auc_img:>7.4f}")
    print(f"{'Tabular-Only':<25} | {acc_tab * 100:>6.2f}%   | {auc_tab:>7.4f}")
    print(f"{'Dual-Stream (Full)':<25} | {acc_full * 100:>6.2f}%   | {auc_full:>7.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()