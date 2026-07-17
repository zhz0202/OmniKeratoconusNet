import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# ==========================================
# 0. 全局路径与特征配置
# ==========================================
CSV_PATH = "/home/user24/yxyuce/dataset_A_pseudo_labeled.csv"
# ★ 确保这个路径和你那段成功代码里的 video_root 完全一致 ★
IMG_ROOT_DIR = "/home/user24/yxyucev1/data/ORBSCAN_Dataset"

CAT_COLS = ['eye', 'gender']
CONT_COLS = ['kmax_value_D', 'pachy_thinnest_um', 'pachy_thinnest_x', 'pachy_thinnest_y', 'asphericity_anterior',
             'asphericity_posterior']


# ==========================================
# 1. 多模态数据集构建 (完美复刻你的精准拼接逻辑)
# ==========================================
class MultiModalDataset(Dataset):
    def __init__(self, df, img_root_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_root_dir = img_root_dir
        self.transform = transform

        # 预先扫描匹配率
        matched_count = 0
        for idx, row in self.df.iterrows():
            p_code = row['raw_patient_code']
            eye = row['raw_eye']
            # 直接拼接文件夹路径：例如 /.../ORBSCAN_Dataset/TAR2N/OD
            folder_path = os.path.join(self.img_root_dir, p_code, eye)

            if os.path.exists(folder_path) and len(os.listdir(folder_path)) > 0:
                matched_count += 1

        print(f"🎯 最终战绩：成功为 {matched_count} / {len(self.df)} 条病历精准匹配到了地形图！")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 1. 提取表格特征 (使用已经转成 0/1 的数字列)
        cat_feat = torch.tensor(row[CAT_COLS].astype(int).values, dtype=torch.long)
        cont_feat = torch.tensor(row[CONT_COLS].astype(float).values, dtype=torch.float32)
        label = torch.tensor(int(row['pseudo_label_3class']), dtype=torch.long)

        # 2. 提取图像 (使用我们单独保留的纯血字符串列)
        p_code = row['raw_patient_code']
        eye = row['raw_eye']
        folder_path = os.path.join(self.img_root_dir, p_code, eye)

        img_tensor = torch.zeros((3, 224, 224), dtype=torch.float32)
        has_img = False

        if os.path.exists(folder_path):
            # 优先选择 Pachymetry (厚度图)，如果没有就随便抓一张有效的图
            target_name = f"{p_code}_{eye}_Pachymetry.png"
            img_path = os.path.join(folder_path, target_name)

            if not os.path.exists(img_path):
                # 备用方案：抓取该文件夹下第一张图片
                imgs = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg'))]
                if imgs:
                    img_path = os.path.join(folder_path, imgs[0])
                else:
                    img_path = None

            if img_path and os.path.exists(img_path):
                try:
                    # 统一转换为三通道 RGB 图像以适应 ResNet
                    image = Image.open(img_path).convert('RGB')
                    if self.transform:
                        img_tensor = self.transform(image)
                    has_img = True
                except Exception:
                    pass

        return img_tensor, cat_feat, cont_feat, label, has_img


def prepare_multimodal_data(csv_path, img_dir):
    df = pd.read_csv(csv_path)

    # ★ 核心修复：单独保留一份原汁原味的字符列用于图片拼接 ★
    df['raw_patient_code'] = df['patient_code'].astype(str).str.strip()
    df['raw_eye'] = df['eye'].astype(str).str.strip()

    # 表格特征预处理
    for c in CAT_COLS:
        df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    for c in CONT_COLS:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(df[c].mean())
    df[CONT_COLS] = StandardScaler().fit_transform(df[CONT_COLS])

    # 图像预处理增强
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['pseudo_label_3class'])

    print("--- 正在构建训练集 ---")
    train_ds = MultiModalDataset(df_train, img_dir, transform=transform)
    print("--- 正在构建测试集 ---")
    test_ds = MultiModalDataset(df_test, img_dir, transform=transform)

    cat_dims = [len(df[c].unique()) for c in CAT_COLS]
    return train_ds, test_ds, cat_dims


# ==========================================
# 2. 模态自适应双流网络
# ==========================================
class OmniKeratoconusNet(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls=3, feat_dim=128):
        super().__init__()

        resnet = models.resnet18(pretrained=True)
        self.img_branch = nn.Sequential(
            *list(resnet.children())[:-1],
            nn.Flatten(),
            nn.Linear(resnet.fc.in_features, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.tab_emb = nn.ModuleList([nn.Embedding(d, 128) for d in cat_dims])
        self.tab_proj = nn.Linear(1, 128)
        self.tab_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 8, batch_first=True, dropout=0.1), 3)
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

    def forward(self, img, tab_cat, tab_cont):
        img_feat = self.img_branch(img)
        tab_feat = self.forward_tab(tab_cat, tab_cont)

        # 核心创新：Modality Dropout 迫使模型左右互搏
        if self.training:
            drop_prob = torch.rand(1).item()
            if drop_prob < 0.15:
                img_feat = torch.zeros_like(img_feat)
            elif drop_prob >= 0.15 and drop_prob < 0.30:
                tab_feat = torch.zeros_like(tab_feat)

        fused_feat = torch.cat([img_feat, tab_feat], dim=1)
        return self.classifier(fused_feat)


# ==========================================
# 3. 联合训练
# ==========================================
def main():
    print("\n" + "=" * 50)
    print(" 🌟 启动跨模态双流网络联合训练 (Stage 2 & 3)")
    print("=" * 50)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"激活计算设备: {device}")

    train_ds, test_ds, cat_dims = prepare_multimodal_data(CSV_PATH, IMG_ROOT_DIR)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = OmniKeratoconusNet(cat_dims, len(CONT_COLS), n_cls=3).to(device)

    weights = torch.tensor([1.0, 3.3, 1.2], dtype=torch.float).to(device)
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    epochs = 40
    print("\n开始端到端联合训练 (包含模态丢弃机制)...")
    for ep in range(epochs):
        model.train()
        total_loss = 0
        correct, total = 0, 0

        for img, cat, cont, label, has_img in train_loader:
            img, cat, cont, label = img.to(device), cat.to(device), cont.to(device), label.to(device)

            opt.zero_grad()
            outputs = model(img, cat, cont)
            loss = crit(outputs, label)
            loss.backward()
            opt.step()

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total += label.size(0)
            correct += (preds == label).sum().item()

        acc = correct / total
        print(
            f"Epoch [{ep + 1:02d}/{epochs}] - Loss: {total_loss / len(train_loader):.4f} - Train Acc: {acc * 100:.2f}%")

    print("\n✅ 多模态联合训练大功告成！")
    save_path = '/home/user24/yxyuce/omni_keratoconus_net.pth'
    torch.save(model.state_dict(), save_path)
    print(f"🎉 你的【全能模态自适应大脑】权重已永久保存至: {save_path}")


if __name__ == "__main__":
    main()