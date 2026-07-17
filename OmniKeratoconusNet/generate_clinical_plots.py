import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_curve, auc, confusion_matrix, classification_report
import timm
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 0. 全局字体与大字号配置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False

# 统一放大全局基础字号
plt.rcParams['font.size'] = 16
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

OUTPUT_DIR = "/home/user24/yxyuce/结果"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 路径与类配置
CSV_PATH = "/home/user24/yxyuce/dataset_A_pseudo_labeled.csv"
IMG_ROOT_DIR = "/home/user24/yxyucev1/data/ORBSCAN_Dataset"
MODEL_PATH = "/home/user24/yxyuce/omni_keratoconus_net_swin.pth"

CAT_COLS = ['eye', 'gender']
CONT_COLS = ['kmax_value_D', 'pachy_thinnest_um', 'pachy_thinnest_x', 'pachy_thinnest_y', 'asphericity_anterior',
             'asphericity_posterior']
CLASSES = ['Normal', 'Subclinical', 'Severe']


# ==========================================
# 1. 声明网络
# ==========================================
class OmniKeratoconusNet(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls=3, feat_dim=128):
        super().__init__()
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=0)
        self.img_proj = nn.Sequential(nn.Linear(768, feat_dim), nn.ReLU(), nn.Dropout(0.3))
        self.tab_emb = nn.ModuleList([nn.Embedding(d, 128) for d in cat_dims])
        self.tab_proj = nn.Linear(1, 128)
        self.tab_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 8, batch_first=True), 3)
        self.tab_fc = nn.Linear(128, feat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 2, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_cls)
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

        if mode == 'img_only':
            tab_feat = torch.zeros_like(tab_feat)
            img_feat = img_feat * 1.5
        elif mode == 'tab_only':
            img_feat = torch.zeros_like(img_feat)
            tab_feat = tab_feat * 1.5

        fused_feat = torch.cat([img_feat, tab_feat], dim=1)
        return self.classifier(fused_feat)


# ==========================================
# 2. 数据加载器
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

        p_code, eye = str(row['raw_patient_code']).strip(), str(row['raw_eye']).strip()
        folder_path = os.path.join(self.img_root_dir, p_code, eye)
        img_tensor = torch.zeros((3, 224, 224), dtype=torch.float32)

        if os.path.exists(folder_path):
            img_path = os.path.join(folder_path, f"{p_code}_{eye}_Pachymetry.png")
            if not os.path.exists(img_path):
                imgs = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg'))]
                if imgs: img_path = os.path.join(folder_path, imgs[0])
            if img_path and os.path.exists(img_path):
                try:
                    img_tensor = self.transform(Image.open(img_path).convert('RGB'))
                except:
                    pass
        return img_tensor, cat_feat, cont_feat, label


def get_test_loader():
    df = pd.read_csv(CSV_PATH)
    df['raw_patient_code'] = df['patient_code']
    df['raw_eye'] = df['eye']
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


# ==========================================
# 3. 提取结果与绘图
# ==========================================
def extract_predictions(model, loader, device, mode):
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
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def print_class_metrics(y_true, y_pred, title):
    print(f"\n[{title}] 细粒度临床指标:")
    cm = confusion_matrix(y_true, y_pred)
    for i, cls_name in enumerate(CLASSES):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - tp - fp - fn
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f"  - {cls_name:<12}: Sensitivity={sensitivity * 100:.2f}%, Specificity={specificity * 100:.2f}%")


def main():
    print("🚀 启动临床评估与可视化绘图模块...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader, cat_dims = get_test_loader()

    model = OmniKeratoconusNet(cat_dims, len(CONT_COLS)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    y_true, y_pred_full, y_prob_full = extract_predictions(model, loader, device, mode='full')
    _, y_pred_tab, _ = extract_predictions(model, loader, device, mode='tab_only')

    print_class_metrics(y_true, y_pred_full, "Dual-Stream (Full)")
    print_class_metrics(y_true, y_pred_tab, "Tabular Only")

    # 2. 绘制混淆矩阵 (放大内部字体与标题)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    sns.heatmap(confusion_matrix(y_true, y_pred_tab), annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=CLASSES, yticklabels=CLASSES, annot_kws={'family': 'Times New Roman', 'size': 18})
    axes[0].set_title('Tabular Only (Primary Care)', fontname='Times New Roman', fontsize=20, pad=15)
    axes[0].set_ylabel('True Label', fontname='Times New Roman', fontsize=18)
    axes[0].set_xlabel('Predicted Label', fontname='Times New Roman', fontsize=18)
    axes[0].tick_params(axis='both', which='major', labelsize=16)

    sns.heatmap(confusion_matrix(y_true, y_pred_full), annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=CLASSES, yticklabels=CLASSES, annot_kws={'family': 'Times New Roman', 'size': 18})
    axes[1].set_title('Dual-Stream (Full Modality)', fontname='Times New Roman', fontsize=20, pad=15)
    axes[1].set_ylabel('True Label', fontname='Times New Roman', fontsize=18)
    axes[1].set_xlabel('Predicted Label', fontname='Times New Roman', fontsize=18)
    axes[1].tick_params(axis='both', which='major', labelsize=16)

    # 放大 Colorbar 字号
    cbar_0 = axes[0].collections[0].colorbar
    cbar_0.ax.tick_params(labelsize=14)
    cbar_1 = axes[1].collections[0].colorbar
    cbar_1.ax.tick_params(labelsize=14)

    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, 'Figure_Confusion_Matrices.png')
    plt.savefig(cm_path, dpi=300)
    print(f"\n✅ 混淆矩阵图已保存至 {cm_path}")

    # 3. 绘制 ROC 曲线 (放大图例与坐标系)
    plt.figure(figsize=(9, 7))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for i in range(3):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_prob_full[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], lw=3, label=f'{CLASSES[i]} (AUC = {roc_auc:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('1 - Specificity (False Positive Rate)', fontname='Times New Roman', fontsize=18)
    plt.ylabel('Sensitivity (True Positive Rate)', fontname='Times New Roman', fontsize=18)
    plt.title('Multi-class ROC Curves for Dual-Stream Architecture', fontname='Times New Roman', fontsize=20, pad=15)

    plt.xticks(fontsize=16, fontname='Times New Roman')
    plt.yticks(fontsize=16, fontname='Times New Roman')
    plt.legend(loc="lower right", prop={'family': 'Times New Roman', 'size': 16})
    plt.grid(alpha=0.3)

    roc_path = os.path.join(OUTPUT_DIR, 'Figure_ROC_Curves.png')
    plt.savefig(roc_path, dpi=300)
    print(f"✅ ROC 曲线图已保存至 {roc_path}")


if __name__ == "__main__":
    main()