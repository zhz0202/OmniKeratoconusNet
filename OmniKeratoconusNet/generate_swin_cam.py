import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from sklearn.preprocessing import StandardScaler, LabelEncoder
import timm
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
# 引入顶刊标配的可视化库
from pytorch_grad_cam import GradCAMPlusPlus  # 使用更高级的 ++ 版本，热力图更平滑
from pytorch_grad_cam.utils.image import show_cam_on_image

# ==========================================
# 0. 路径配置
# ==========================================
CSV_PATH = "/home/user24/yxyuce/dataset_A_pseudo_labeled.csv"
IMG_ROOT_DIR = "/home/user24/yxyucev1/data/ORBSCAN_Dataset"
MODEL_PATH = "/home/user24/yxyuce/omni_keratoconus_net_swin.pth"
OUTPUT_DIR = "/home/user24/yxyuce/swin_attention_maps"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

CAT_COLS = ['eye', 'gender']
CONT_COLS = ['kmax_value_D', 'pachy_thinnest_um', 'pachy_thinnest_x', 'pachy_thinnest_y', 'asphericity_anterior',
             'asphericity_posterior']


# ==========================================
# 1. 声明 Swin 双流架构 (与训练完全一致)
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
        self.classifier = nn.Sequential(nn.Linear(feat_dim * 2, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_cls))

    def forward_tab(self, cat, cont):
        cat_embs = [e(cat[:, i]).unsqueeze(1) for i, e in enumerate(self.tab_emb)]
        cont_embs = self.tab_proj(cont.unsqueeze(-1))
        x = torch.cat(cat_embs + [cont_embs], dim=1) if len(cat_embs) > 0 else cont_embs
        tab_out = self.tab_enc(x).mean(dim=1)
        return self.tab_fc(tab_out)

    def forward(self, img, tab_cat, tab_cont):
        raw_img_feat = self.swin(img)
        img_feat = self.img_proj(raw_img_feat)
        tab_feat = self.forward_tab(tab_cat, tab_cont)
        fused_feat = torch.cat([img_feat, tab_feat], dim=1)
        return self.classifier(fused_feat)


# ==========================================
# 2. 包装器：欺骗 CAM 库，让它只关注图像流
# ==========================================
class OmniSwinWrapper(nn.Module):
    def __init__(self, model, cat_tensor, cont_tensor):
        super().__init__()
        self.model = model
        self.cat = cat_tensor
        self.cont = cont_tensor

    def forward(self, x):
        return self.model(x, self.cat, self.cont)


# 因为 timm 的 Swin 输出是 (B, H, W, C)，我们需要把它重塑为 (B, C, H, W) 才能画图
def reshape_transform(tensor, height=7, width=7):
    result = tensor.permute(0, 3, 1, 2)
    return result


# ==========================================
# 3. 寻找潜伏期样本并生成高级注意力图
# ==========================================
def main():
    print("🚀 启动 Swin 视觉注意力提取引擎...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df = pd.read_csv(CSV_PATH)
    cat_dims = [len(df[c].unique()) for c in CAT_COLS]

    model = OmniKeratoconusNet(cat_dims, len(CONT_COLS)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 锁定 timm Swin Transformer 的最后一层 Normalization 层
    target_layers = [model.swin.layers[-1].blocks[-1].norm1]

    df['raw_patient_code'] = df['patient_code'].astype(str).str.strip()
    df['raw_eye'] = df['eye'].astype(str).str.strip()
    latent_df = df[df['pseudo_label_3class'] == 1].head(15)

    for c in CAT_COLS: latent_df[c] = LabelEncoder().fit_transform(latent_df[c].astype(str))
    for c in CONT_COLS: latent_df[c] = pd.to_numeric(latent_df[c], errors='coerce').fillna(0)

    found = 0
    for idx, row in latent_df.iterrows():
        p_code = row['raw_patient_code']
        eye = row['raw_eye']
        folder_path = os.path.join(IMG_ROOT_DIR, p_code, eye)

        if os.path.exists(folder_path):
            img_path = os.path.join(folder_path, f"{p_code}_{eye}_Pachymetry.png")
            if not os.path.exists(img_path): continue

            # 读取原图并归一化到 0-1 (用于叠加显示)
            rgb_img = cv2.imread(img_path, 1)[:, :, ::-1]
            rgb_img = cv2.resize(rgb_img, (224, 224))
            rgb_img = np.float32(rgb_img) / 255

            img_tensor = transform(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
            cat_tensor = torch.tensor([row[CAT_COLS].astype(int).values], dtype=torch.long).to(device)
            cont_tensor = torch.tensor([row[CONT_COLS].astype(float).values], dtype=torch.float32).to(device)

            # 动态包装模型
            wrapped_model = OmniSwinWrapper(model, cat_tensor, cont_tensor)

            # 构建 CAM 对象
            cam = GradCAMPlusPlus(model=wrapped_model, target_layers=target_layers, reshape_transform=reshape_transform)

            # 提取目标类别 (1: 潜伏期) 的热力图
            targets = [ClassifierOutputTarget(1)]  # 1 代表潜伏期
            grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0, :]

            # 叠加到原图上
            cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            # 拼接展示：原图 | 注意力图
            result_img = np.hstack((np.uint8(255 * rgb_img), cam_image))

            save_path = os.path.join(OUTPUT_DIR, f"Swin_Attention_{p_code}_{eye}.png")
            Image.fromarray(result_img).save(save_path)
            found += 1
            print(f"📸 成功提取注意力图: {save_path}")

        if found >= 5:
            break

    print(f"\n✅ 完美收工！请前往 {OUTPUT_DIR} 文件夹查看 Transformer 的全局视觉焦点。")


if __name__ == "__main__":
    main()