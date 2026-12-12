# TagCLIP 复现与扩展实验指南（本组）

> 本仓库是 [TagCLIP](https://github.com/linyq2117/TagCLIP)（AAAI 2024）的复现与扩展。
> 我们做了四件事：**完整复现**论文的多标签分类结果，并在此之上完成**消融实验、聚合策略优化、阈值敏感性与错误分析**三项扩展。
> 本文档让任何组员都能从零把代码跑起来、复现出全部数字。

---

## 一、环境搭建

**重要：不要照抄原仓库 README 的 `torch==1.9.0`，那套在现在的显卡上装不上。我们用下面这套，已验证可跑。**

```bash
# 1. 建 Python 3.9 独立环境（Python 必须是 3.9，3.10+ 会撞老依赖）
conda create -n tagclip python=3.9 -y
conda activate tagclip

# 2. pip 走清华镜像（国内快，避免连不上 PyPI）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 装 torch + torchvision（约 2GB，耐心等）
pip install torch==2.2.2 torchvision==0.17.2

# 4. 装 numpy 和 opencv（版本必须锁死，原因见"常见坑"第 3、4 条）
pip install "numpy==1.26.4" "opencv-python==4.10.0.84"

# 5. 装其余依赖
pip install ftfy regex tqdm ttach lxml

# 6. 验证 GPU 能被 torch 看到（最后必须输出 True）
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

预期最后一行：`2.2.2+cu121 True`。

> 若输出 `False` 或报 `_ARRAY_API` 错误，说明 numpy 版本不对，回到第 4 步重装 `numpy==1.26.4`。

---

## 二、数据与权重下载

代码本身不含数据和权重，这两样要单独下（几 GB，放本地再传服务器，或服务器直接下都行）。

### 2.1 VOC2007 测试集（复现分类线必下）

- 官方：`http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar`
- 镜像：`https://pjreddie.com/media/files/VOCtest_06-Nov-2007.tar`
- 大小约 430MB，解压后 4952 张测试图。

```bash
mkdir -p ~/datasets && cd ~/datasets
tar -xf VOCtest_06-Nov-2007.tar
# 解压后图片在 VOCdevkit/VOC2007/JPEGImages/（共 4952 张）
```

### 2.2 COCO2014 验证集（复现分类线第二数据集）

- 官方：`http://images.cocodataset.org/zips/val2014.zip`
- 大小约 6.2GB，解压后 val2014/ 目录约 40504 张图。

```bash
cd ~/datasets
mkdir -p COCO2014 && cd COCO2014
unzip val2014.zip
# 解压后图片在 val2014/ 目录
```

### 2.3 CLIP 权重 ViT-B/16（必下）

- URL：`https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt`
- 大小约 350MB，放 `~/pretrained_models/clip/` 下。

```bash
mkdir -p ~/pretrained_models/clip
# 用浏览器下这个 URL，或 curl 下载后放进去
```

> **国内下载提示**：上面三个源都是国外 CDN，服务器或本机直连可能很慢（我们实测过 9KB/s）。建议本机挂代理用浏览器下，再 scp/FileZilla 传到服务器。

---

## 三、目录结构

下完代码、数据、权重后，按下面放（`--img_root` 等参数指向这些路径即可，路径不强求完全一致）：

```
~/TagCLIP/                              # 本仓库代码
~/datasets/
├── VOCdevkit/VOC2007/JPEGImages/       # VOC2007 测试图（4952 张）
└── COCO2014/val2014/                   # COCO2014 验证图
~/pretrained_models/clip/ViT-B-16.pt    # CLIP 权重
```

---

## 四、复现论文分类结果

激活环境后，进入代码目录，跑下面两条命令。**默认参数就是原版 TagCLIP，不用改任何代码。**

### 4.1 VOC2007（预期 mAP 0.928）

```bash
cd ~/TagCLIP
conda activate tagclip
python classify.py \
  --img_root ~/datasets/VOCdevkit/VOC2007/JPEGImages/ \
  --split_file ./imageset/voc2007/test_cls.txt \
  --model_path ~/pretrained_models/clip/ViT-B-16.pt \
  --dataset voc2007
```

### 4.2 COCO2014（预期 mAP 0.687，约 25~50 分钟）

```bash
python classify.py \
  --img_root ~/datasets/COCO2014/val2014/ \
  --split_file ./imageset/coco2014/val_cls.txt \
  --model_path ~/pretrained_models/clip/ViT-B-16.pt \
  --dataset coco2014
```

> 想边跑边存结果，末尾加 `2>&1 | tee voc2007_result.txt`（把输出同时抄进文件）。

---

## 五、扩展实验（我们组的贡献）

以下开关都是我们加进 `classify.py` 的，**不影响默认行为**（不加这些参数时，跑的就是原版）。

### 5.1 消融实验（验证 DMAR / CWR 的贡献）

| 配置 | 命令 | 预期 mAP |
|---|---|---|
| 完整 TagCLIP | （默认，无参数） | 92.81 |
| 去掉 DMAR | `--no_dmar` | 92.66 |
| 去掉 CWR | `--no_cwr` | 92.30 |
| 纯 patch-level | `--no_dmar --no_cwr` | 92.03 |

例：

```bash
python classify.py --img_root ~/datasets/VOCdevkit/VOC2007/JPEGImages/ \
  --split_file ./imageset/voc2007/test_cls.txt \
  --model_path ~/pretrained_models/clip/ViT-B-16.pt \
  --dataset voc2007 --no_dmar
```

### 5.2 聚合策略 + 层选择

- 聚合方式 `--agg {max,mean,topk}`，top-k 用 `--topk K`：

| 聚合方式 | 命令 | 预期 mAP |
|---|---|---|
| **top-k (k=10)** | `--agg topk --topk 10` | **92.90（最优）** |
| max（原版） | 默认 | 92.81 |
| top-k (k=20) | `--agg topk --topk 20` | 92.79 |
| top-k (k=50) | `--agg topk --topk 50` | 92.40 |
| mean | `--agg mean` | 86.77 |

- 注意力层选择 `--layer_start N`（默认 8）：

| 起始层 | 命令 | 预期 mAP |
|---|---|---|
| **8（原版最优）** | 默认 | **92.81** |
| 0 / 4 / 6 / 10 | `--layer_start 0` 等 | 92.21 / 92.49 / 92.62 / 92.22 |

### 5.3 阈值敏感性 + 错误分析

加 `--dump_scores`，把每张图的 20 类分数和真实标签导出成 npz，供离线分析：

```bash
python classify.py --img_root ~/datasets/VOCdevkit/VOC2007/JPEGImages/ \
  --split_file ./imageset/voc2007/test_cls.txt \
  --model_path ~/pretrained_models/clip/ViT-B-16.pt \
  --dataset voc2007 --dump_scores
```

> 导出文件在 `./results_phase4/voc2007_scores.npz`。

导出的 npz 含三样：`scores`（每图 20 类分数）、`labels`（真实标签）、`class_names`（类名）。可自行写脚本扫阈值、算逐类 AP。

---

## 六、预期结果对照表

| 实验 | 我们的结果 | 论文 |
|---|---|---|
| 复现 VOC2007 | mAP 92.81 | 92.8 |
| 复现 COCO2014 | mAP 68.71 | 68.8 |
| 消融（完整 / 无DMAR / 无CWR / 纯patch） | 92.81 / 92.66 / 92.30 / 92.03 | — |
| 聚合优化 top-k (k=10) | **92.90** | 92.81（原版 max） |
| 层选择 | layer 8 最优 | — |

---

## 七、常见坑（务必读，都是踩过的）

1. **Python 必须是 3.9**。服务器的 base 环境常见 3.13，直接跑会撞墙。一定 `conda create -n tagclip python=3.9` 建独立环境。
2. **torch 装 2.2.2，不是 1.9**。原 README 的 1.9 装不上或跑不了新版 CUDA。2.2.2 结果与论文一致（已验证）。
3. **numpy 锁死 1.26.4**。装 opencv 时容易被拽到 numpy 2.x，导致 torch 报 `_ARRAY_API not found`。装完务必确认 `python -c "import numpy; print(numpy.__version__)"` 是 1.26.4。
4. **opencv 锁死 4.10**。opencv 5.x 会强制升级 numpy 到 2.x，连锁崩溃。
5. **国外源下载慢**。数据和权重走浏览器 + 代理最稳，服务器直连可能 9KB/s。
6. **跑长任务用 `tee` 存结果**。终端一关结果就没了，末尾加 `2>&1 | tee result.txt` 留底。
7. **GPU 用 `CUDA_VISIBLE_DEVICES=0` 指定**。实验室服务器多卡共用时，避免抢别人的卡。

---

## 八、本组的贡献边界（写论文务必分清）

- **原论文的**：Local-to-Global 三步框架（patch-level classification → DMAR → CWR）、免训练的思想、CLIP 骨干。
- **我们组的**：① 新环境完整复现；② 消融实验；③ top-k 均值池化优化（+0.09）；④ 层选择验证 + 阈值敏感性 + 错误分析。

写论文时不要把原论文的方法说成自己的，具体见《TagCLIP 扩展实验说明文档》。
