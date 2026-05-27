import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import ClassificationModel

class ImprovedYOLOv8Classifier(nn.Module):
    """
    改进的YOLOv8分类模型
    融合多尺度特征融合和注意力机制
    """
    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()

        # 加载基础的YOLOv8n-cls骨干网络
        if pretrained:
            try:
                self.backbone = ClassificationModel('yolov8n-cls')
                print("Loaded pretrained YOLOv8n-cls model")
            except:
                self.backbone = ClassificationModel()
                print("Warning: Failed to load pretrained model, using default")
        else:
            self.backbone = ClassificationModel()

        # 获取模型的所有层
        all_layers = list(self.backbone.model.children())

        # 提取不同尺度的特征层
        self.layer1 = nn.Sequential(*all_layers[0:3])   # 64通道
        self.layer2 = nn.Sequential(*all_layers[3:5])  # 128通道
        self.layer3 = nn.Sequential(*all_layers[5:9])  # 256通道

        # 通道调整层（统一调整到256通道）
        self.conv_p3 = nn.Conv2d(64, 256, 1)
        self.conv_p4 = nn.Conv2d(128, 256, 1)

        # 注意力机制
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.Hardswish(),
            nn.Linear(128, 256),
            nn.Sigmoid()
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # 提取多尺度特征
        p3 = self.layer1(x)   # 64通道
        p4 = self.layer2(p3)  # 128通道
        p5 = self.layer3(p4)  # 256通道

        # 调整p3和p4的尺寸和通道数到p5的尺寸
        p3_adjusted = F.adaptive_avg_pool2d(p3, (p5.shape[2], p5.shape[3]))
        p3_adjusted = self.conv_p3(p3_adjusted)  # 64 -> 64

        p4_adjusted = F.adaptive_avg_pool2d(p4, (p5.shape[2], p5.shape[3]))
        p4_adjusted = self.conv_p4(p4_adjusted)  # 128 -> 128

        # 特征融合
        fused = p5 + p3_adjusted + p4_adjusted

        # 应用注意力
        attn = self.attention(fused)
        attn = attn.unsqueeze(-1).unsqueeze(-1)
        enhanced = fused * attn

        # 分类
        output = self.classifier(enhanced)
        return output

def get_model(num_classes=5, pretrained=True):
    """
    获取改进的YOLOv8分类模型
    """
    model = ImprovedYOLOv8Classifier(num_classes=num_classes, pretrained=pretrained)
    return model

if __name__ == '__main__':
    # 测试模型
    print("Testing model...")
    model = get_model(num_classes=5, pretrained=False)

    # 测试输入
    test_input = torch.randn(1, 3, 224, 224)
    test_output = model(test_input)

    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {test_output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Model test passed!")
