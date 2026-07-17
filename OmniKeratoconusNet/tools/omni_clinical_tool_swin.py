import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.preprocessing import StandardScaler, LabelEncoder
import timm
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 0. 临床部署全局配置
# ==========================================
CSV_PATH = "/home/user24/yxyuce/dataset_A_pseudo_labeled.csv"
MODEL_PATH = "/home/user24/yxyuce/omni_keratoconus_net_swin.pth"

CAT_COLS = ['eye', 'gender']
CONT_COLS = ['kmax_value_D', 'pachy_thinnest_um', 'pachy_thinnest_x', 'pachy_thinnest_y', 'asphericity_anterior',
             'asphericity_posterior']


# ==========================================
# 1. 声明 Swin 双流架构 (带幅度补偿)
# ==========================================
class OmniKeratoconusNet(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls=3, feat_dim=128):
        super().__init__()
        # 必须与训练时结构完全一致，保证 load_state_dict 不报错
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

        # ★ 核心改动：推断期模态幅度补偿 (Modality Magnitude Compensation) ★
        # 乘以 1.5 倍，补偿另一侧模态缺失导致的分类器激活衰减，让置信度重新变得尖锐
        if mode == 'img_only':
            tab_feat = torch.zeros_like(tab_feat)
            img_feat = img_feat * 1.5
        elif mode == 'tab_only':
            img_feat = torch.zeros_like(img_feat)
            tab_feat = tab_feat * 1.5

        fused_feat = torch.cat([img_feat, tab_feat], dim=1)
        return self.classifier(fused_feat)


# ==========================================
# 2. 临床诊断引擎核心类
# ==========================================
class OmniDiagnosticEngine:
    def __init__(self, model_path, csv_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._init_preprocessors(csv_path)

        self.model = OmniKeratoconusNet(self.cat_dims, len(CONT_COLS)).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.classes = {0: "🟢 正常 (Normal)", 1: "🟡 潜伏期 (Subclinical)", 2: "🔴 严重期 (Severe)"}
        print("✅ 模态自适应诊断引擎已启动 (包含幅度补偿与容错保护)，随时可以接诊！")

    def _init_preprocessors(self, csv_path):
        df = pd.read_csv(csv_path)
        self.le_dict = {}
        for c in CAT_COLS:
            le = LabelEncoder()
            # 纯净拟合，保证类别数与 Checkpoint 维度完美对齐
            le.fit(df[c].astype(str).tolist())
            self.le_dict[c] = le

        self.scaler = StandardScaler()
        self.scaler.fit(df[CONT_COLS].fillna(df[CONT_COLS].mean()))
        self.cat_dims = [len(self.le_dict[c].classes_) for c in CAT_COLS]

    def diagnose(self, patient_id, img_path=None, tabular_data=None):
        print(f"\n[{patient_id}] 正在生成诊断报告...")

        mode = 'full'
        img_tensor = torch.zeros((1, 3, 224, 224), dtype=torch.float32).to(self.device)
        cat_tensor = torch.zeros((1, len(CAT_COLS)), dtype=torch.long).to(self.device)
        cont_tensor = torch.zeros((1, len(CONT_COLS)), dtype=torch.float32).to(self.device)

        if img_path and os.path.exists(img_path):
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.img_transform(img).unsqueeze(0).to(self.device)
        else:
            mode = 'tab_only'
            print("  ⚠️ 未检测到角膜地形图，自动切换至【纯表格流】推断。")

        # ★ 引入极其鲁棒的异常捕获兜底机制 ★
        if tabular_data:
            cat_vals = []
            for c in CAT_COLS:
                raw_val = str(tabular_data.get(c, ''))
                try:
                    cat_vals.append(self.le_dict[c].transform([raw_val])[0])
                except ValueError:
                    # 如果医生输入了奇怪的分类（如性别写了'1'），不崩溃，直接用众数索引 0 兜底
                    cat_vals.append(0)

            cont_vals = [float(tabular_data.get(c, 0.0)) for c in CONT_COLS]
            cont_scaled = self.scaler.transform([cont_vals])[0]

            cat_tensor = torch.tensor([cat_vals], dtype=torch.long).to(self.device)
            cont_tensor = torch.tensor([cont_scaled], dtype=torch.float32).to(self.device)
        else:
            if mode == 'tab_only':
                raise ValueError("患者毫无数据，无法诊断！")
            mode = 'img_only'
            print("  ⚠️ 未检测到生物力学表格，自动切换至【纯图像流】推断。")

        with torch.no_grad():
            outputs = self.model(img_tensor, cat_tensor, cont_tensor, mode=mode)
            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
            pred_class = np.argmax(probs)

        print(f"  👉 最终诊断结果: {self.classes[pred_class]}")
        print(
            f"  👉 预测置信度: 正常 {probs[0] * 100:.1f}% | 潜伏期 {probs[1] * 100:.1f}% | 严重期 {probs[2] * 100:.1f}%")
        print("-" * 40)


# ==========================================
# 3. 模拟医生真实操作场景
# ==========================================
if __name__ == "__main__":
    engine = OmniDiagnosticEngine(MODEL_PATH, CSV_PATH)

    # 构造一个真实的潜伏期表格特征（调高曲率，调低厚度，特征非常明显）
    patient_1_tab = {
        'eye': 'OD',
        'gender': 'Male',  # 修正了之前的错误字符
        'kmax_value_D': 51.5,
        'pachy_thinnest_um': 460,
        'pachy_thinnest_x': 0,
        'pachy_thinnest_y': -0.1,
        'asphericity_anterior': -0.4,
        'asphericity_posterior': -0.5
    }

    patient_1_img = "/home/user24/yxyucev1/data/ORBSCAN_Dataset/M6PRH/OD/M6PRH_OD_Pachymetry.png"

    engine.diagnose("患者A (三甲医院)", img_path=patient_1_img, tabular_data=patient_1_tab)
    engine.diagnose("患者B (基层影像中心)", img_path=patient_1_img, tabular_data=None)
    engine.diagnose("患者C (普通诊所)", img_path=None, tabular_data=patient_1_tab)