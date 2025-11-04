import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import seaborn as sns
from tqdm import tqdm
import math

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
print(f"使用设备: {device}")


# ==================== Transformer组件 ====================

class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制"""

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer编码器块"""

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop
        )
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ==================== CNN + Transformer 混合模型 ====================

class CNNTransformerHybrid(nn.Module):
    """
    混合架构：
    1. CNN提取局部特征
    2. 将特征图转换为序列
    3. Transformer处理全局关系
    4. 分类头输出结果
    """

    def __init__(self, num_classes=4, img_size=224, patch_size=16, embed_dim=512,
                 depth=6, num_heads=8, mlp_ratio=4., drop_rate=0.1):
        super().__init__()

        # ========== CNN特征提取器 ==========
        # 使用ResNet作为backbone
        resnet = models.resnet18(pretrained=True)
        self.cnn_features = nn.Sequential(*list(resnet.children())[:-2])  # 去掉最后的池化和FC层

        # CNN输出特征图大小计算
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, img_size, img_size)
            cnn_output = self.cnn_features(dummy_input)
            _, cnn_channels, h, w = cnn_output.shape

        # ========== 特征图到序列的转换 ==========
        self.num_patches = (h // patch_size) * (w // patch_size)
        patch_dim = cnn_channels * patch_size * patch_size

        # Patch embedding
        self.patch_embed = nn.Conv2d(cnn_channels, embed_dim,
                                     kernel_size=patch_size, stride=patch_size)

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # ========== Transformer编码器 ==========
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                drop=drop_rate,
                attn_drop=drop_rate
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # ========== 分类头 ==========
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(embed_dim // 2, num_classes)
        )

        # 初始化位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.shape[0]

        # 1. CNN特征提取
        x = self.cnn_features(x)  # [B, C, H, W]

        # 2. Patch embedding
        x = self.patch_embed(x)  # [B, embed_dim, H', W']
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]

        # 3. 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_patches+1, embed_dim]

        # 4. 添加位置编码
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # 5. Transformer编码
        for blk in self.transformer_blocks:
            x = blk(x)

        x = self.norm(x)

        # 6. 分类输出（使用CLS token）
        cls_token_final = x[:, 0]
        x = self.head(cls_token_final)

        return x


# ==================== 轻量级版本（更适合小数据集）====================

class LightweightCNNTransformer(nn.Module):
    """轻量级混合模型，适合较小的医学影像数据集"""

    def __init__(self, num_classes=4, img_size=224, embed_dim=256,
                 depth=4, num_heads=4, drop_rate=0.1):
        super().__init__()

        # 简单的CNN backbone
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7))  # 固定输出大小
        )

        # 特征维度转换
        self.feature_proj = nn.Linear(256, embed_dim)

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, 49 + 1, embed_dim))  # 7x7 + cls
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Transformer
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=2.,  # 减小MLP比例
                drop=drop_rate,
                attn_drop=drop_rate
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.shape[0]

        # CNN特征提取
        x = self.cnn(x)  # [B, 256, 7, 7]

        # 转换为序列
        x = x.permute(0, 2, 3, 1).reshape(B, -1, 256)  # [B, 49, 256]
        x = self.feature_proj(x)  # [B, 49, embed_dim]

        # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # 位置编码
        x = x + self.pos_embed

        # Transformer
        for blk in self.transformer_blocks:
            x = blk(x)

        x = self.norm(x)

        # 分类
        cls_output = x[:, 0]
        x = self.classifier(cls_output)

        return x


# ==================== 数据集类 ====================

class BrainTumorDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['glioma', 'meningioma', 'notumor', 'pituitary']  # 修改为实际的文件夹名称
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.images = []
        self.labels = []

        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.jpg', '.png', '.jpeg')):
                        self.images.append(os.path.join(class_dir, img_name))
                        self.labels.append(self.class_to_idx[class_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# ==================== 训练和评估函数 ====================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="训练中")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 更新进度条
        pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})

    accuracy = 100. * correct / total
    avg_loss = running_loss / len(loader)
    return avg_loss, accuracy


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="验证中"):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100. * correct / total
    avg_loss = running_loss / len(loader)
    return avg_loss, accuracy, all_preds, all_labels


# ==================== 数据增强 ====================

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


# ==================== 改进的可视化函数 ====================

def plot_training_curves(train_losses, train_accs, val_losses, val_accs):
    """
    Plot training and validation curves for loss and accuracy

    Parameters:
    - train_losses: List of training losses
    - train_accs: List of training accuracies
    - val_losses: List of validation losses
    - val_accs: List of validation accuracies
    """
    plt.figure(figsize=(14, 5))

    # Subplot 1: Loss curves
    plt.subplot(1, 2, 1)
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2, marker='o', markersize=5)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=5)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Cross-Entropy Loss', fontsize=12)
    plt.title('Model Loss vs Training Epochs\n(Lower values indicate better predictions)', fontsize=14)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)

    # Add annotation for minimum loss
    min_val_loss_idx = val_losses.index(min(val_losses))
    plt.annotate(f'Min Val Loss: {min(val_losses):.4f}',
                 xy=(min_val_loss_idx + 1, min(val_losses)),
                 xytext=(min_val_loss_idx + 1, min(val_losses) + 0.1),
                 arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                 fontsize=9)

    # Subplot 2: Accuracy curves
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Train Accuracy', linewidth=2, marker='o', markersize=5)
    plt.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2, marker='s', markersize=5)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Classification Accuracy (%)', fontsize=12)
    plt.title('Model Accuracy vs Training Epochs\n(Higher values indicate better classification)', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 105)  # Set y-axis range

    # Add annotation for maximum accuracy
    max_val_acc_idx = val_accs.index(max(val_accs))
    plt.annotate(f'Max Val Acc: {max(val_accs):.2f}%',
                 xy=(max_val_acc_idx + 1, max(val_accs)),
                 xytext=(max_val_acc_idx + 1, max(val_accs) - 5),
                 arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                 fontsize=9)

    plt.tight_layout()
    plt.savefig('training_curves_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(y_true, y_pred, classes):
    """
    Plot confusion matrix heatmap

    Parameters:
    - y_true: True labels
    - y_pred: Predicted labels
    - classes: List of class names
    """
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Calculate accuracy for each class
    class_accuracy = cm.diagonal() / cm.sum(axis=1) * 100

    plt.figure(figsize=(10, 8))

    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Number of Samples'})

    # Set labels and title
    plt.xlabel('Predicted Label\n(Model\'s prediction of tumor type)', fontsize=12)
    plt.ylabel('True Label\n(Actual tumor type)', fontsize=12)
    plt.title('Brain Tumor Classification Confusion Matrix\n(Higher diagonal values indicate better classification)',
              fontsize=14)

    # Add accuracy info for each class
    accuracy_text = "Per-class Accuracy:\n"
    for i, (cls, acc) in enumerate(zip(classes, class_accuracy)):
        accuracy_text += f"{cls}: {acc:.1f}%\n"

    plt.text(len(classes) + 0.5, len(classes) / 2, accuracy_text,
             fontsize=10, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Add explanation text
    plt.figtext(0.5, 0.02,
                'Note: Numbers in the matrix show how many samples of each true class were predicted as each class.\n' +
                'Diagonal values represent correct classifications, off-diagonal values represent misclassifications.',
                ha='center', fontsize=9, wrap=True)

    plt.tight_layout()
    plt.savefig('confusion_matrix_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_performance_metrics(y_true, y_pred, classes):
    """
    Plot detailed performance metrics
    """
    precision, recall, f1_score, _ = precision_recall_fscore_support(y_true, y_pred, average=None)

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    rects1 = ax.bar(x - width, precision, width, label='Precision')
    rects2 = ax.bar(x, recall, width, label='Recall')
    rects3 = ax.bar(x + width, f1_score, width, label='F1-Score')

    ax.set_xlabel('Tumor Classes', fontsize=12)
    ax.set_ylabel('Score (0-1)', fontsize=12)
    ax.set_title(
        'Brain Tumor Classification Performance Metrics by Class\n(Precision: accuracy of positive predictions | Recall: coverage of actual positives)',
        fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=8)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    plt.savefig('performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_model_architecture():
    """
    Plot model architecture diagram
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Hide axes
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Draw model architecture flow
    # Input image
    rect1 = plt.Rectangle((0.5, 7), 1.5, 1.5, fill=True, facecolor='lightblue', edgecolor='black')
    ax.add_patch(rect1)
    ax.text(1.25, 7.75, 'Input Image\n224×224×3', ha='center', va='center', fontsize=10)

    # CNN feature extraction
    rect2 = plt.Rectangle((3, 7), 2, 1.5, fill=True, facecolor='lightgreen', edgecolor='black')
    ax.add_patch(rect2)
    ax.text(4, 7.75, 'CNN Feature\nExtraction\n(ResNet/Custom)', ha='center', va='center', fontsize=10)

    # Feature maps
    rect3 = plt.Rectangle((6, 7), 1.5, 1.5, fill=True, facecolor='lightyellow', edgecolor='black')
    ax.add_patch(rect3)
    ax.text(6.75, 7.75, 'Feature Maps\n7×7×256', ha='center', va='center', fontsize=10)

    # Patch embedding
    rect4 = plt.Rectangle((3, 4.5), 2, 1.5, fill=True, facecolor='lightcoral', edgecolor='black')
    ax.add_patch(rect4)
    ax.text(4, 5.25, 'Patch Embedding\n+ Positional\nEncoding', ha='center', va='center', fontsize=10)

    # Transformer
    rect5 = plt.Rectangle((6, 4.5), 2, 1.5, fill=True, facecolor='plum', edgecolor='black')
    ax.add_patch(rect5)
    ax.text(7, 5.25, 'Transformer\nEncoder', ha='center', va='center', fontsize=10)

    # Classification head
    rect6 = plt.Rectangle((3.5, 2), 2, 1.5, fill=True, facecolor='lightgray', edgecolor='black')
    ax.add_patch(rect6)
    ax.text(4.5, 2.75, 'Classification\nHead\n(MLP)', ha='center', va='center', fontsize=10)

    # Output
    rect7 = plt.Rectangle((7, 2), 1.5, 1.5, fill=True, facecolor='gold', edgecolor='black')
    ax.add_patch(rect7)
    ax.text(7.75, 2.75, 'Output\n4 Classes', ha='center', va='center', fontsize=10)

    # Draw arrows
    arrows = [
        ((2, 7.75), (3, 7.75)),  # Input to CNN
        ((5, 7.75), (6, 7.75)),  # CNN to feature maps
        ((6.75, 7), (4, 6)),  # Feature maps to patch embedding
        ((5, 5.25), (6, 5.25)),  # Patch embedding to Transformer
        ((7, 4.5), (4.5, 3.5)),  # Transformer to classification head
        ((5.5, 2.75), (7, 2.75))  # Classification head to output
    ]

    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='->', lw=2, color='black'))

    plt.title('CNN-Transformer Hybrid Model Architecture', fontsize=16, pad=20)

    # Add description
    plt.figtext(0.5, 0.05,
                'CNN extracts local features → Transformer models global relationships → Output classification results',
                ha='center', fontsize=12, style='italic')

    plt.tight_layout()
    plt.savefig('model_architecture.png', dpi=300, bbox_inches='tight')
    plt.show()


# ==================== 主训练函数 ====================

def main():
    # 超参数
    batch_size = 16
    num_epochs = 30
    learning_rate = 0.0001

    # 数据准备
    train_transform, val_transform = get_transforms()

    # 假设数据集路径
    train_dataset = BrainTumorDataset('data/Training', transform=train_transform)
    val_dataset = BrainTumorDataset('data/Testing', transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 模型选择
    # model = CNNTransformerHybrid(num_classes=4).to(device)  # 完整版本
    model = LightweightCNNTransformer(num_classes=4).to(device)  # 轻量版本

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # 训练循环
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    best_acc = 0

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch + 1}/{num_epochs}')

        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

        # 验证
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)

        # 更新学习率
        scheduler.step()

        # 记录
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
        print(f'验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%')

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'results/best_cnn_transformer_model.pth')
            print(f'保存最佳模型，准确率: {best_acc:.2f}%')

    # 绘制训练曲线
    plot_training_curves(train_losses, train_accs, val_losses, val_accs)

    # 最终评估
    model.load_state_dict(torch.load('results/best_cnn_transformer_model.pth'))
    _, _, preds, labels = validate(model, val_loader, criterion, device)

    # 分类报告
    classes = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']  # 保持显示名称不变
    print('\n分类报告:')
    print(classification_report(labels, preds, target_names=classes))

    # 混淆矩阵
    plot_confusion_matrix(labels, preds, classes)

    # 性能指标图
    plot_performance_metrics(labels, preds, classes)



if __name__ == "__main__":
    main()