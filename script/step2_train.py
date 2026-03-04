import os
import argparse
import random  # 用于Batch内部的打乱
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from tqdm import tqdm
from torch.utils.data import DataLoader, Sampler

# 导入自定义的数据集类 (读取 .npy 残差特征)
from step2_dataset import ResidualFeatureDataset
# 导入自定义的模型 (基于 Swin Transformer 的分类器)
from swin_classifier import SwinClassifier


# ==========================================
#  自定义平衡采样器 (BalancedBatchSampler)
# 作用: 解决工业缺陷检测中良品(OK)多、次品(NG)少的严重不平衡问题。
# 策略: 强制每个 Batch 中 OK 和 NG 的数量严格按照 1:1 组成。
# ==========================================
class BalancedBatchSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size

        # 1. 获取数据集中所有样本的标签
        self.labels = [s['label'] for s in dataset.samples]

        # 2. 分离 OK (Label=0) 和 NG (Label=1) 的索引
        self.ok_indices = [i for i, x in enumerate(self.labels) if x == 0]
        self.ng_indices = [i for i, x in enumerate(self.labels) if x == 1]

        # 安全性检查：确保两个类别都有数据
        if len(self.ng_indices) == 0:
            raise ValueError("没有找到 NG 样本! 无法进行平衡采样。")
        if len(self.ok_indices) == 0:
            raise ValueError("没有找到 OK 样本! 无法进行平衡采样。")

        self.n_ok = len(self.ok_indices)
        self.n_ng = len(self.ng_indices)
        self.half_batch = batch_size // 2  # 一半OK，一半NG

        # 3. 计算一个 Epoch 需要多少个 Batch
        # 工业场景下通常 OK 远多于 NG，所以以 OK 的数量为基准，确保每个 OK 至少被训练一次
        self.n_batches = math.ceil(self.n_ok / self.half_batch)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        # 1. 每个 Epoch 开始时，打乱 OK 和 NG 池子的顺序
        ok_perm = torch.randperm(self.n_ok).tolist()
        ng_perm = torch.randperm(self.n_ng).tolist()

        # 由于 NG 数量少，为了填满 Batch，需要将 NG 的索引循环复制，直到数量足够
        needed_ng = self.n_batches * self.half_batch
        while len(ng_perm) < needed_ng:
            ng_perm.extend(torch.randperm(self.n_ng).tolist())

        # 截取刚好够用的 NG 长度
        ng_perm = ng_perm[:needed_ng]

        # 2. 组装 Batch
        for i in range(self.n_batches):
            # 提取一半 OK
            start_ok = i * self.half_batch
            end_ok = min((i + 1) * self.half_batch, self.n_ok)

            curr_ok_batch = ok_perm[start_ok:end_ok]
            # 如果结尾处的 OK 不够一半了（比如除不尽的情况），就随机从 OK 池子里补齐
            if len(curr_ok_batch) < self.half_batch:
                curr_ok_batch += random.choices(ok_perm, k=(self.half_batch - len(curr_ok_batch)))

            # 提取一半 NG
            start_ng = i * self.half_batch
            end_ng = (i + 1) * self.half_batch
            curr_ng_batch = ng_perm[start_ng:end_ng]

            # 合并 OK 和 NG 组成完整的 Batch
            batch_indices = curr_ok_batch + curr_ng_batch

            # ✅ 强烈建议：在此混洗，防止模型学到 "前半段总是0, 后半段总是1" 的错误位置偏见
            random.shuffle(batch_indices)

            yield batch_indices


# ==========================================
#  Focal Loss (焦点损失函数)
# 作用: 解决难易样本不平衡。对于容易分类的样本降低权重，强迫模型关注那些难区分的边缘样本。
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction

        # Alpha 用于控制类别的基础权重 (例如给NG更高的基础权重)
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        elif isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([1 - alpha, alpha])
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        # 计算基础的交叉熵损失
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        # pt 反映了模型对该样本分类的置信度 (越接近 1 说明模型越有把握)
        pt = torch.exp(-ce_loss)
        # 核心：(1 - pt)**gamma，置信度越高的样本，产生的损失衰减得越厉害
        loss = (1 - pt) ** self.gamma * ce_loss

        # 应用类别权重
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets.data.view(-1))
            loss = loss * at

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


# ==========================================
# 📊 验证函数 (Validation)
# 作用: 在验证集上评估模型，统计整体准确率、OK准确率(防过杀)和NG准确率(防漏报)
# ==========================================
def validate(model, dataloader, criterion, device):
    model.eval()  # 切换到评估模式 (关闭 Dropout 和 BatchNorm 等)
    total_loss = 0.0

    # 统计计数器
    correct = 0      # 整体正确数
    total = 0        # 整体样本数

    correct_ok = 0   # 预测正确的 OK 数量
    total_ok = 0     # 实际的 OK 总数

    correct_ng = 0   # 预测正确的 NG 数量
    total_ng = 0     # 实际的 NG 总数

    with torch.no_grad():  # 验证阶段不计算梯度，节省显存并加速
        for residuals, labels in dataloader:
            residuals = residuals.to(device)
            labels = labels.to(device)

            logits = model(residuals)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            # 找到概率最大的类别作为预测结果
            _, predicted = torch.max(logits, 1)

            # 1. 统计总体情况
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # 2. 分类别统计 (利用布尔掩码)
            mask_ok = (labels == 0)
            mask_ng = (labels == 1)

            total_ok += mask_ok.sum().item()
            total_ng += mask_ng.sum().item()

            correct_ok += (predicted[mask_ok] == 0).sum().item()
            correct_ng += (predicted[mask_ng] == 1).sum().item()

    avg_loss = total_loss / len(dataloader)

    # 计算准确率 (加上 1e-6 防止分母为 0 导致报错)
    acc_total = 100. * correct / (total + 1e-6)
    acc_ok = 100. * correct_ok / (total_ok + 1e-6)
    acc_ng = 100. * correct_ng / (total_ng + 1e-6)

    return avg_loss, acc_total, acc_ok, acc_ng


# ==========================================
#  主训练流程
# ==========================================
def main(args):
    # 1. 准备日志和保存路径
    current_time = datetime.now().strftime('%b%d_%H-%M-%S')
    log_path = os.path.join(args.log_dir, f'residual_train_{current_time}')
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\n Start Training | Device: {device}")
    print(f" Data Path: {args.data_root}")
    print(f" Log Path: {log_path}")
    print(f" Params: Method={args.residual_method}, Gamma={args.focal_gamma}, Alpha={args.focal_alpha}")

    writer = SummaryWriter(log_dir=log_path) # 初始化 TensorBoard 记录器

    # 2. 加载数据集
    print("\n⏳ Loading pre-computed residual features...")
    train_dataset = ResidualFeatureDataset(args.data_root, split='train')
    val_dataset = ResidualFeatureDataset(args.data_root, split='test')

    if len(train_dataset) == 0:
        print("❌ Error: No training data found.")
        return

    # 3. 设置 DataLoader
    print("\n Initializing Strictly Balanced Batch Sampler (1:1)...")

    # 平衡采样要求 batch_size 必须为偶数
    if args.batch_size % 2 != 0:
        print(f" Warning: Batch size {args.batch_size} is odd! Fixing to {args.batch_size - 1}")
        args.batch_size -= 1

    if args.batch_size < 2:
        raise ValueError("Batch size must be at least 2 for balanced sampling.")

    # 训练集使用自定义的平衡采样器
    balanced_sampler = BalancedBatchSampler(train_dataset, batch_size=args.batch_size)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=balanced_sampler,
        num_workers=args.num_workers
    )

    # 验证集使用正常的顺序读取即可
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    # 4. 初始化模型 (Swin Classifier)
    model = SwinClassifier(
        img_size=(32, 32),
        patch_size=1,
        in_chans=1024,   # 残差特征的通道数
        num_classes=2,   # 0=OK, 1=NG
        embed_dim=1024,
        depths=[4],
        num_heads=[32],
        window_size=8,
        residual_method=args.residual_method,
        image_cls=True
    ).to(device)

    # 5. 初始化优化器、损失函数和学习率调度器
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma).to(device)

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    # 使用余弦退火学习率，学习率会像平滑的波浪一样缓慢下降到 eta_min
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.eta_min)

    best_acc = 0.0
    global_step = 0

    print(f"🔥 Training Start: {args.epochs} Epochs, {total_steps} Total Steps.\n")

    # 6. 开始 Epoch 循环
    for epoch in range(args.epochs):
        model.train() # 切换到训练模式

        epoch_correct = 0
        epoch_total = 0

        # 初始化进度条
        pbar = tqdm(enumerate(train_loader), total=steps_per_epoch,
                    desc=f"Epoch {epoch + 1}/{args.epochs}", leave=True)

        for batch_idx, (residuals, labels) in pbar:
            global_step += 1

            # 数据搬运到 GPU/CPU
            residuals = residuals.to(device)
            labels = labels.to(device)

            # 前向传播与反向传播标准三步曲
            optimizer.zero_grad()            # 清空历史梯度
            logits = model(residuals)        # 前向传播得到预测结果
            loss = criterion(logits, labels) # 计算损失
            loss.backward()                  # 反向传播计算梯度
            optimizer.step()                 # 更新网络权重

            # 更新学习率
            scheduler.step()

            # 统计当前 Batch 的准确率
            curr_loss = loss.item()
            _, predicted = torch.max(logits, 1)

            batch_total = labels.size(0)
            epoch_total += batch_total
            batch_correct = (predicted == labels).sum().item()
            epoch_correct += batch_correct

            train_acc = 100. * epoch_correct / epoch_total
            current_lr = optimizer.param_groups[0]['lr']

            # 进度条
            pbar.set_postfix({'loss': f'{curr_loss:.4f}', 'acc': f'{train_acc:.2f}%', 'lr': f'{current_lr:.2e}'})

            # 写入 TensorBoard 供可视化监控
            writer.add_scalar('Train/Step_Loss', curr_loss, global_step)
            writer.add_scalar('Train/Step_Accuracy', 100. * batch_correct / batch_total, global_step)
            writer.add_scalar('Learning_Rate', current_lr, global_step)

            # 7. 定期进行验证 (Validation)
            if global_step % args.val_interval == 0:
                val_loss, val_acc_total, val_acc_ok, val_acc_ng = validate(model, val_loader, criterion, device)
                model.train() # 验证完切回训练模式

                # 记录验证指标
                writer.add_scalar('Val/Loss', val_loss, global_step)
                writer.add_scalar('Val/Acc_Total', val_acc_total, global_step)
                writer.add_scalar('Val/Acc_OK', val_acc_ok, global_step)
                writer.add_scalar('Val/Acc_NG', val_acc_ng, global_step)

                # 打印验证结果
                tqdm.write("=" * 45)
                tqdm.write(f"   [Step {global_step}] Validation Results:")
                tqdm.write(f"   • Loss:        {val_loss:.4f}")
                tqdm.write(f"   • Total Acc:   {val_acc_total:.2f}%")
                tqdm.write(f"   • OK Acc:      {val_acc_ok:.2f}% (防误杀)")
                tqdm.write(f"   • NG Acc:      {val_acc_ng:.2f}% (防漏报)")
                tqdm.write("=" * 45)

                # 保存最佳模型 (以验证集整体准确率为准，也可根据实际业务需求改为以 NG Acc 为准)
                if val_acc_total > best_acc:
                    best_acc = val_acc_total
                    save_path = os.path.join(args.save_dir, 'best_residual_model.pth')
                    torch.save(model.state_dict(), save_path)
                    tqdm.write(f"   ⭐ New Best Model Saved! (Total Acc: {best_acc:.2f}%)")

                # 定期保存过程模型，防止意外中断
                torch.save(model.state_dict(), os.path.join(args.save_dir, f'{global_step}_model.pth'))

    writer.close()
    print("\n✅ Training Complete!")


# ==========================================
# ⚙️ 参数解析器
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description='Train Swin Classifier on Residual Features')

    parser.add_argument('--data_root', type=str, default='../data', help='Dataset root directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints_residual', help='Model save directory')
    parser.add_argument('--log_dir', type=str, default='./runs', help='TensorBoard log directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch Size')
    parser.add_argument('--lr', type=float, default=1e-5, help='Initial learning rate')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--device', type=str, default='cuda', help='cuda or cpu')
    parser.add_argument('--val_interval', type=int, default=40, help='Validate and save model every N steps')
    parser.add_argument('--residual_method', type=str, default='sub', choices=['square', 'abs', 'sub'],
                        help='Residual processing method')
    parser.add_argument('--focal_gamma', type=float, default=4.0, help='Focal Loss gamma')
    parser.add_argument('--focal_alpha', type=str, default=None, help='Focal Loss alpha (class weights)')
    parser.add_argument('--eta_min', type=float, default=1e-6, help='Minimum LR for Cosine Annealing')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)