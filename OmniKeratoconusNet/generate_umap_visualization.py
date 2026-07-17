import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import umap
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from generate_clinical_plots import OmniKeratoconusNet, get_test_loader

# ==========================================
# 0. 全局字体与大字号配置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['font.size'] = 16

OUTPUT_DIR = "/home/user24/yxyuce/结果"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


class UMAPFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.model = original_model

    def forward(self, img, tab_cat, tab_cont):
        raw_img_feat = self.model.swin(img)
        img_feat = self.model.img_proj(raw_img_feat)
        tab_feat = self.model.forward_tab(tab_cat, tab_cont)
        fused_feat = torch.cat([img_feat, tab_feat], dim=1)
        return fused_feat


def main():
    print("🚀 启动潜空间特征提取与 UMAP 降维引擎...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    loader, cat_dims = get_test_loader()
    base_model = OmniKeratoconusNet(cat_dims, 6).to(device)
    base_model.load_state_dict(torch.load("/home/user24/yxyuce/omni_keratoconus_net_swin.pth", map_location=device))

    extractor = UMAPFeatureExtractor(base_model).to(device)
    extractor.eval()

    features_list, labels_list, kmax_list = [], [], []

    print("⏳ 正在抽取高维融合特征...")
    with torch.no_grad():
        for img, cat, cont, label in loader:
            img, cat, cont = img.to(device), cat.to(device), cont.to(device)
            features = extractor(img, cat, cont)
            features_list.append(features.cpu().numpy())
            labels_list.append(label.cpu().numpy())
            kmax_list.append(cont[:, 0].cpu().numpy())

    X_high_dim = np.vstack(features_list)
    y_labels = np.concatenate(labels_list)
    y_kmax = np.concatenate(kmax_list)

    print("⏳ 正在运行 UMAP 降维算法...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
    embedding = reducer.fit_transform(X_high_dim)

    # 绘制对比双图 (增加画布宽度以容纳大字体)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    classes = ['Normal', 'Subclinical', 'Severe']

    # 子图 (a)
    scatter1 = axes[0].scatter(embedding[:, 0], embedding[:, 1], c=y_labels, cmap='Set1', s=30, alpha=0.85)
    axes[0].set_title('(a) Pathological Manifold (Colored by Class)', fontname='Times New Roman', fontsize=20, pad=15)
    axes[0].axis('off')

    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=plt.cm.Set1(i / 2.), markersize=14) for i in
               range(3)]
    axes[0].legend(handles, classes, loc='best', prop={'family': 'Times New Roman', 'size': 18})

    # 子图 (b)
    scatter2 = axes[1].scatter(embedding[:, 0], embedding[:, 1], c=y_kmax, cmap='viridis', s=30, alpha=0.85)
    axes[1].set_title('(b) Biomechanical Gradient (Colored by Kmax)', fontname='Times New Roman', fontsize=20, pad=15)
    axes[1].axis('off')

    cbar = plt.colorbar(scatter2, ax=axes[1])
    cbar.set_label('Kmax Value (Normalized)', rotation=270, labelpad=25, fontname='Times New Roman', fontsize=18)
    cbar.ax.tick_params(labelsize=16)
    for t in cbar.ax.get_yticklabels():
        t.set_fontname('Times New Roman')

    plt.tight_layout()
    umap_path = os.path.join(OUTPUT_DIR, 'Figure_UMAP_Latent_Space.png')
    # 使用更高分辨率和紧凑边框保存
    plt.savefig(umap_path, dpi=400, bbox_inches='tight')
    print(f"🎉 特征解耦可视化大字号版已保存至 {umap_path}")


if __name__ == "__main__":
    main()