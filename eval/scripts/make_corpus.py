"""生成评测语料（模块五 5.5.1）。

对应方案要求："选择一个具体的研究方向（如'Transformer 在计算机视觉中的应用'），
收集 10-20 篇相关论文"。

⚠️ **语料来源声明（重要，必须同步写入评测报告）**

本脚本生成的 12 篇文档是**围绕真实技术事实撰写的合成语料**，不是真实论文全文。
原因：课程方案要求使用 CVPR/ICCV 等真实论文，但真实论文的版权与获取方式应由
小组自行确定；在没有真实 PDF 的情况下，用"零语料"无法开展任何评测工作。

因此本语料的作用是：**让评测流程、指标计算、Bad Case 分析在真实流程下跑通**。
拿到真实论文后，把 PDF 放入 ``data/raw/`` 并用同一套脚本重跑即可，
脚本与评测集格式无需改动。

语料的事实性依据：各条内容对应公开的真实技术事实（ViT 的 patch 划分与
ImageNet-21k 预训练、Swin 的窗口注意力、DETR 的二分匹配损失、
DDIM 的确定性采样加速、CLIP 的对比预训练等）。**数值为示意值**，
不可作为科研引用。

用法::

    python -m eval.scripts.make_corpus                      # 写入 data/raw/
    python -m eval.scripts.make_corpus --out eval/_work/raw  # 指定输出目录
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# 提交包根 / 仓库根定位（提交包内源码在 code/ 下，脚本与测试在包根同级）
_HERE = Path(__file__).resolve().parent
PACKAGE, ROOT = _HERE.parent, None
for _candidate in (_HERE, *_HERE.parents):
    for _repo in (_candidate / 'code', _candidate):
        if (_repo / 'src' / '__init__.py').exists():
            PACKAGE, ROOT = _candidate, _repo
            break
    if ROOT is not None:
        break
if ROOT is None:                       # 兜底：避免把盘符根当成仓库
    PACKAGE, ROOT = _HERE.parent, _HERE.parent / 'code'
sys.path.insert(0, str(ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DIRECTION = "Transformer 在计算机视觉中的应用"

CORPUS: Dict[str, str] = {

"01_vit.md": """# 论文 01：An Image is Worth 16x16 Words — Vision Transformer

## Abstract
本文提出 Vision Transformer（ViT），将图像切分为 16×16 的 patch 序列，
直接使用标准 Transformer 编码器进行分类，不再依赖卷积结构。
在 ImageNet-21k 上预训练后，ViT 在 ImageNet 上达到 88.5% 的 Top-1 准确率。

## Method
输入图像被划分为固定大小的 patch，每个 patch 线性投影为一个 token 向量，
并加上可学习的位置编码。分类头使用一个额外的 [CLS] token 的输出。
模型使用多头自注意力（multi-head self-attention）建模 patch 之间的全局依赖。
训练采用 AdamW 优化器与余弦学习率调度。

## Experiments
在小数据集上直接训练时，ViT 的表现弱于同规模的 ResNet；
但在大规模数据上预训练后可以超越卷积网络。
消融实验显示，位置编码与大规模预训练都不可省略。

## Discussion
ViT 的主要代价是计算复杂度随 patch 数平方增长，
因此高分辨率输入会显著增加显存占用与推理时间。
""",

"02_swin.md": """# 论文 02：Swin Transformer — 层次化窗口注意力

## Abstract
Swin Transformer 引入层次化结构与移动窗口注意力，将自注意力限制在局部窗口内，
使计算复杂度随图像尺寸线性增长。在 COCO 检测任务上达到 58.7 的 box AP。

## Method
模型分为四个阶段，每个阶段通过 patch merging 下采样，特征图分辨率逐级减半。
注意力在窗口内计算，相邻层之间使用移动窗口以允许跨窗口信息交换。
这种层次化设计使 Swin 可以直接替换卷积主干网络用于目标检测与语义分割。

## Experiments
在 ImageNet 分类上，Swin-Tiny 达到 81.3% 的 Top-1 准确率。
在 COCO 上相比 ResNet-50 主干提升约 4 个点的检测精度。
在 ADE20K 语义分割上达到 53.5 的 mIoU。

## Discussion
窗口大小是关键超参数：窗口过小会限制建模范围，
窗口过大会显著增加计算量，常用取值为 7。
""",

"03_detr.md": """# 论文 03：DETR — 端到端目标检测

## Abstract
DETR 将目标检测建模为集合预测问题，去除锚框与非极大值抑制（NMS），
使用二分匹配损失实现端到端训练。在 COCO 上达到 42.0 的 AP。

## Method
模型由 CNN 主干、Transformer 编码器-解码器与预测头组成。
解码器使用固定数量的可学习 object queries，每个 query 输出一个预测框。
训练使用匈牙利算法（Hungarian algorithm）在预测与真值之间做二分匹配，
匹配代价同时考虑分类分数与边界框的 L1 距离和 GIoU 损失。

## Experiments
DETR 在 COCO 上达到 42.0 AP，其中大目标 AP 为 63.1，小目标 AP 仅 20.5。
训练需要 500 个 epoch 才能收敛，比 Faster R-CNN 慢约 10 倍。

## Discussion
DETR 的收敛速度慢是主要缺点，后续工作 Deformable DETR 通过稀疏注意力缓解。
小目标检测性能偏弱，与 Transformer 在高分辨率特征图上的计算代价有关。
""",

"04_dino.md": """# 论文 04：DINO — 自监督 Vision Transformer

## Abstract
DINO 提出一种自蒸馏式的自监督学习方法，无需标签即可训练 Vision Transformer。
训练得到的特征在 k-NN 分类与线性探测上表现优异，在 ImageNet 上
线性探测达到 78.2% 的 Top-1 准确率。

## Method
训练使用学生网络与教师网络两个分支，教师网络的参数由学生网络参数的
指数滑动平均（EMA）更新。为避免坍塌，使用 centering 与 sharpening 两种机制。
多裁剪策略（multi-crop）让学生网络在不同尺度视图之间保持一致。

## Experiments
DINO 训练得到的自注意力图具有清晰的对象分割语义，
无需任何分割监督即可定位目标主体。
在 ImageNet 线性探测上达到 78.2%。
""",

"05_clip.md": """# 论文 05：CLIP — 图文对比预训练

## Abstract
CLIP 使用 4 亿图文对进行对比预训练，学习可迁移的视觉-语言联合表征。
在 ImageNet 上零样本分类达到 76.2% 的 Top-1 准确率，无需任何 ImageNet 训练样本。

## Method
模型包含图像编码器与文本编码器两个分支，分别编码图像与文本描述，
通过对比损失（InfoNCE）拉近匹配图文对、推远不匹配对。
推理时把类别名称填入提示模板（如 "a photo of a {class}"）生成文本嵌入，
与图像嵌入做相似度比较完成零样本分类。

## Experiments
在 27 个数据集上的零样本迁移评估中，CLIP 平均优于有监督的 ResNet-50。
提示模板的措辞对零样本精度影响显著，工程上常使用多个模板集成。

## Discussion
CLIP 的局限是缺乏细粒度空间理解能力，对计数与位置关系类问题表现较差。
""",

"06_mae.md": """# 论文 06：MAE — 掩码自编码器

## Abstract
MAE 提出掩码自编码器的预训练范式，随机掩蔽 75% 的 patch，
仅对可见 patch 编码，再重建被掩蔽的部分。在 ImageNet 上微调达到 87.8% 的 Top-1 准确率。

## Method
编码器只处理未被掩蔽的 patch，因此预训练计算量大幅降低。
解码器是一个轻量网络，接收编码器输出与掩码 token，重建被掩蔽 patch 的像素值。
损失函数为被掩蔽 patch 上的均方误差（MSE）。

## Experiments
掩蔽比例是关键超参数：75% 的掩蔽比例显著优于 50%。
预训练速度快，在同样的训练时间内精度高于对比学习方法。

## Discussion
MAE 说明图像的自监督预训练不需要复杂的对比损失，
只需重建任务即可，因为图像 patch 的冗余度远低于语言 token。
""",

"07_ddpm_ddim.md": """# 论文 07：DDPM 与 DDIM — 扩散模型加速采样

## Abstract
DDPM 通过逐步去噪生成图像，质量优异但采样需要约 1000 步。
DDIM 提出非马尔可夫扩散过程，可在 50 步内生成质量接近的图像，采样速度提升约 20 倍。

## Method
DDPM 定义前向加噪过程与反向去噪过程，训练目标是预测所加噪声。
DDIM 重新推导反向过程，使采样具有确定性，并允许跳过若干中间步骤。
去噪网络采用 U-Net，并在低分辨率层引入自注意力。

## Experiments
在 CIFAR-10 上 DDPM 的 FID 为 3.17，DDIM 在 50 步时的 FID 为 4.16。
采样步数从 1000 降到 50 时，端到端采样时间从约 20 秒降到约 1 秒。

## Discussion
采样速度慢是扩散模型落地的主要瓶颈，
后续一致性模型（consistency models）进一步将采样压缩到 1 至 4 步。
""",

"08_swin_detection.md": """# 论文 08：ViT 主干在检测任务上的适配研究

## Abstract
本文系统性比较 ViT 与 Swin 作为检测主干时的表现差异，
发现层次化结构与窗口注意力更适合密集预测任务。

## Method
实验在 COCO 上使用相同的检测头，仅替换主干网络。
ViT 主干使用固定分辨率的单尺度特征图，Swin 主干输出四个尺度。
所有模型均使用 ImageNet-21k 与 ImageNet-1k 两阶段预训练。

## Experiments
Swin-Tiny 主干达到 47.2 AP，ViT-Small 主干达到 44.5 AP。
在 ADE20K 语义分割上，Swin 的 mIoU 为 53.5，ViT 为 49.8。
推理速度方面，Swin 因窗口注意力在小分辨率特征图上更快。

## Discussion
结论是：分类任务的结论不能直接迁移到检测与分割任务，
多尺度特征对密集预测任务至关重要。
""",

"09_metrics.md": """# 论文 09：视觉任务评估指标综述

## Abstract
本文梳理计算机视觉各子任务的评估指标，便于跨论文比较。

## 指标定义
图像分类主要使用 Top-1 与 Top-5 准确率（accuracy）。
目标检测使用 AP（average precision）与在不同 IoU 阈值下的 AP50、AP75，
并常按目标尺寸分为小、中、大三档分别报告。
语义分割使用 mIoU（mean Intersection over Union）与像素准确率。
生成任务通常使用 FID（Fréchet Inception Distance）与 IS（Inception Score），
其中 FID 越低越好。
图像-文本检索使用 Recall@1、Recall@5 等召回指标。

## 说明
报告指标时必须说明评测数据集的划分方式与输入分辨率，
否则跨论文数值不可直接比较。
""",

"10_selfsup_compare.md": """# 论文 10：自监督学习方法对比

## Abstract
本文比较对比学习与掩码重建两条自监督技术路线。

## Method
对比学习方法包括 SimCLR、MoCo 与 DINO，共同点是构造正负样本对并优化 InfoNCE 损失。
掩码重建方法以 MAE 为代表，直接重建被掩蔽 patch 的像素。
评估协议使用线性探测（linear probe）与 k-NN 分类，均为冻结表征后训练线性分类器。

## Experiments
在 ImageNet 上，MAE 微调达到 87.8% 的 Top-1 准确率；
DINO 线性探测达到 78.2%；SimCLR 线性探测为 76.5%。
在训练效率方面，MAE 因只编码可见 patch 而明显更快。

## Discussion
两条路线的差异根源在于数据冗余度：图像的 patch 冗余度高，
因此简单的重建任务已经足够困难，无需对比损失。
""",

"11_patch_and_resolution.md": """# 论文 11：Patch 划分与输入分辨率的影响

## Abstract
本文研究 patch 大小与输入分辨率对 Vision Transformer 性能与效率的影响。

## Method
固定模型深度与宽度，仅改变 patch 大小（8、16、32）与输入分辨率（224、384）。
记录准确率、参数量与推理吞吐。

## Experiments
patch=16 是准确率与效率的较优折中；patch=8 的序列长度变为 4 倍，
自注意力计算量随序列长度平方增长，显存占用显著上升。
把输入分辨率从 224 提高到 384，Top-1 准确率提升约 1.5 个点，
但推理时间增加约 2.6 倍。

## Discussion
高分辨率输入的收益递减而代价明显，
实践中通常先用低分辨率预训练再对位置编码做插值微调。
""",

"12_generation_compare.md": """# 论文 12：生成模型路线对比

## Abstract
本文对比扩散模型与生成对抗网络（GAN）在图像生成上的表现。

## Method
GAN 使用生成器与判别器的对抗训练，单步生成。
扩散模型使用逐步去噪，需要多步采样但训练更稳定。

## Experiments
在 CIFAR-10 上，DDPM 的 FID 为 3.17，StyleGAN2 的 FID 为 8.32。
在生成多样性上，扩散模型没有模式坍塌问题，这是 GAN 的常见缺陷。
采样速度方面，GAN 单步生成远快于扩散模型的 50 至 1000 步。

## Discussion
扩散模型的主要缺点是采样成本，GAN 的主要缺点是训练不稳定。
后续工作尝试用蒸馏把扩散模型压缩成少步生成器以兼顾两者。
""",
}


def write_corpus(out_dir: Path, *, clean: bool = False) -> List[Path]:
    """把语料写入目录，返回写入的文件路径列表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for name, text in CORPUS.items():
        path = out_dir / name
        path.write_text(text, encoding="utf-8")
        written.append(path)

    manifest = {
        "direction": DIRECTION,
        "documents": len(CORPUS),
        "total_chars": sum(len(t) for t in CORPUS.values()),
        "source": "合成语料（围绕真实技术事实撰写，数值为示意值，不可作为科研引用）",
        "note": "替换为真实论文时，把 PDF 放入同一目录并重跑评测脚本即可，无需改动代码",
        "files": sorted(CORPUS),
    }
    (out_dir / "_corpus_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成评测语料（12 篇合成文档）")
    parser.add_argument("--out", default=str(ROOT / "data" / "raw"),
                        help="输出目录（默认 data/raw/）")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    written = write_corpus(out_dir)

    total_chars = sum(len(t) for t in CORPUS.values())
    print(f"研究方向：{DIRECTION}")
    print(f"已写入 {len(written)} 篇语料 → {out_dir}")
    print(f"总字符数：{total_chars}")
    print()
    print("⚠ 这些文档是围绕真实技术事实撰写的**合成语料**，用于跑通评测流程。")
    print("  数值为示意值，不可作为科研引用；正式报告需替换为真实论文。")
    print()
    for path in written:
        print(f"  - {path.name}（{len(CORPUS[path.name])} 字符）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
