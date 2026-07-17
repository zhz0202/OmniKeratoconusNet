import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np


# ==========================================
# 1. 重新声明模型架构 (为了加载权重)
# ==========================================
class OmniKeratoconusNet(nn.Module):
    def __init__(self, cat_dims, n_cont, n_cls=3, feat_dim=128):
        super().__init__()

        resnet = models.resnet18(pretrained=False)  # 推理时不需要预训练权重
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
        # 推理阶段没有 Dropout，直接拼接所有可用特征
        fused_feat = torch.cat([img_feat, tab_feat], dim=1)
        return self.classifier(fused_feat)


# ==========================================
# 2. 核心：万能临床诊断引擎
# ==========================================
class ClinicalDiagnosticTool:
    def __init__(self, model_path, cat_dims, n_cont):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 1. 加载双流网络大脑
        print("⚙️ 正在唤醒全能模态自适应大脑...")
        self.model = OmniKeratoconusNet(cat_dims, n_cont, n_cls=3).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()  # 极其重要：开启评估模式

        # 2. 准备图像预处理管道
        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 定义类别标签
        self.class_names = {0: "🟢 正常 (Normal)", 1: "🟡 潜伏期 (Subclinical/Latent)", 2: "🔴 圆锥角膜 (Severe)"}
        print("✅ 诊断引擎初始化完成！\n")

    def predict(self, img_path=None, tabular_cat=None, tabular_cont=None):
        """
        万能推理函数：允许输入任意组合的数据
        """
        # ==========================================
        # 应对策略 A：处理图像输入
        # ==========================================
        if img_path and os.path.exists(img_path):
            image = Image.open(img_path).convert('RGB')
            img_tensor = self.img_transform(image).unsqueeze(0).to(self.device)  # 增加 Batch 维度
            has_img = True
        else:
            # 【核心抗压机制】：医生没给图像，直接生成全零张量顶替
            img_tensor = torch.zeros((1, 3, 224, 224), dtype=torch.float32).to(self.device)
            has_img = False

        # ==========================================
        # 应对策略 B：处理表格输入
        # ==========================================
        if tabular_cat is not None and tabular_cont is not None:
            cat_tensor = torch.tensor([tabular_cat], dtype=torch.long).to(self.device)
            cont_tensor = torch.tensor([tabular_cont], dtype=torch.float32).to(self.device)
            has_tab = True
        else:
            # 【核心抗压机制】：医生没给表格，直接生成全零张量顶替
            cat_tensor = torch.zeros((1, 2), dtype=torch.long).to(self.device)  # 假设有 2 个类别特征
            cont_tensor = torch.zeros((1, 6), dtype=torch.float32).to(self.device)  # 假设有 6 个连续特征
            has_tab = False

        # ==========================================
        # 诊断与输出
        # ==========================================
        if not has_img and not has_tab:
            return "❌ 错误：请至少提供一种模态的数据（图像或表格）！"

        with torch.no_grad():
            outputs = self.model(img_tensor, cat_tensor, cont_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

        pred_idx = np.argmax(probs)
        confidence = probs[pred_idx] * 100

        # 生成诊断报告
        mode_str = []
        if has_img: mode_str.append("角膜地形图")
        if has_tab: mode_str.append("物理表格参数")

        report = (
            f"--- 💡 AI 联合诊断报告 ---\n"
            f"📥 输入模态: {' + '.join(mode_str)}\n"
            f"🔍 诊断结果: {self.class_names[pred_idx]}\n"
            f"📊 置信度: {confidence:.2f}%\n"
            f"   (各类别概率 -> 正常:{probs[0] * 100:.1f}% | 潜伏:{probs[1] * 100:.1f}% | 重度:{probs[2] * 100:.1f}%)\n"
        )
        return report


# ==========================================
# 3. 模拟医生临床调用测试
# ==========================================
if __name__ == "__main__":
    # 假设这是我们之前训练好的模型参数
    MODEL_PATH = '/home/user24/yxyuce/omni_keratoconus_net.pth'
    CAT_DIMS = [2, 2]  # eye 和 gender 的类别数
    N_CONT = 6  # 6 个连续特征

    # 找一张你服务器里真实存在的图片路径测试
    TEST_IMAGE_PATH = '/home/user24/yxyucev1/data/ORBSCAN_Dataset/TAR2N/OD/TAR2N_OD_Pachymetry.png'

    # 模拟经过标准化 (StandardScaler) 处理后的某位患者的表格特征
    TEST_CAT_FEATURES = [0, 1]
    TEST_CONT_FEATURES = [0.5, -1.2, 0.1, 0.3, -0.4, 0.8]

    if os.path.exists(MODEL_PATH):
        # 实例化工具
        doctor_tool = ClinicalDiagnosticTool(MODEL_PATH, CAT_DIMS, N_CONT)

        print("\n🏥 场景 1：顶级三甲医院（全模态输入）")
        print(doctor_tool.predict(img_path=TEST_IMAGE_PATH, tabular_cat=TEST_CAT_FEATURES,
                                  tabular_cont=TEST_CONT_FEATURES))

        print("\n🏥 场景 2：基层眼科门诊（仅有地形图图片，无详细数据）")
        print(doctor_tool.predict(img_path=TEST_IMAGE_PATH, tabular_cat=None, tabular_cont=None))

        print("\n🏥 场景 3：快速验光室（仅能导出表格数据，无影像留存）")
        print(doctor_tool.predict(img_path=None, tabular_cat=TEST_CAT_FEATURES, tabular_cont=TEST_CONT_FEATURES))

    else:
        print("❌ 找不到模型权重文件，请先完成 Stage 2 的训练！")