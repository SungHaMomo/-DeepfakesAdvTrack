# 深伪检测工程说明

本文档说明当前项目如何完成数据预处理、CLIP 线性头训练、推理和评估。当前方案使用 `openai/clip-vit-large-patch14` 的视觉编码器作为冻结 backbone，只训练一个二分类全连接层。

## 1. 当前文件结构

项目根目录当前主要结构如下：

```text
DeepfakesAdvTrack-Spring2026-master/
  VIT_TRAINING_GUIDE.md
  detection/
    data_prepross.py              # Celeb-DF 视频抽帧、人脸检测与裁剪
    prepare_ucas_val.py           # UCAS_AIAS-val 验证集裁脸转换脚本
    train.py                      # CLIP frozen backbone + FC 训练脚本
    inference.py                  # 推理脚本，支持 xception 和 clip_fc
    evaluate.py                   # 根据 xlsx 预测文件计算 AUC
    requirements.txt
    dataset/
      Celeb-DF-v2/                # 原始 Celeb-DF 视频数据
      Celeb/                      # data_prepross.py 生成的训练/验证图片
        train/
        val/                      # Celeb-DF-v2指定的验证集
        train.txt
        val.txt
      UCAS_AIAS-val/              # 课程提供验证集，含 img_list/face_info/labels
        imgs/
        img_list.txt
        face_info.txt
        val_gts.xlsx
      UCAS_AIAS-test1/            # 课程提供测试集，含 img_list/face_info
        imgs/
        img_list.txt
        face_info.txt
      ucas_val/                   # prepare_ucas_val.py 可将UCAS_AIAS-val生成的剪裁后人脸图片作为验证集直接使用
        val/
        val.txt
    model/
      backbone/                   # 下载的clip-vit-large-patch14预训练模型
        clip-vit-large-patch14/   # openai/clip-vit-large-patch14 本地权重
      clip_vit_large_patch14_fc_best.pt   # 全连接层最优参数
      clip_vit_large_patch14_fc_latest.pt # 最新训练参数
    results/
      imecas.xlsx
```

训练脚本默认读取：

```text
detection/dataset/Celeb/train.txt
detection/dataset/Celeb/val.txt
也可以选择使用UCAS_AIAS-val作为验证集
detection/dataset/ucas_val/val.txt
```

其中 `ucas_val/val.txt` 只写文件名，例如 `0.jpg 1`，真实图片位于 `detection/dataset/ucas_val/val/`。`train.py` 已兼容这种结构，会自动到 `val/` 子目录查找图片。

## 2. 数据预处理

Celeb 训练图片由 `detection/data_prepross.py` 从 Celeb-DF 视频中抽帧并裁剪人脸得到：

```powershell
python detection/data_prepross.py --crop-subject --image-ext .jpg --overwrite
```

当前抽帧策略：

- real 视频默认保存 `8` 张图片。
- fake 视频默认保存 `4` 张图片。
- 先处理目标数量的均匀采样帧。
- 如果检测到的人脸数量不足，再从 `目标数量 × 3` 的扩展候选帧中继续检测。
- 检测不到人脸的候选帧直接跳过，不保存原图。
- 输出图片统一保存为 `.jpg`。

### 2.1 人脸识别与裁剪方法

当前脚本使用 OpenCV Haar cascade 检测人脸，不使用身体检测。

加载的检测器：

- `haarcascade_frontalface_default.xml`：正脸检测。
- `haarcascade_profileface.xml`：侧脸检测。

单帧处理流程：

1. 将视频帧转为灰度图。
2. 使用 `cv2.equalizeHist` 做直方图均衡化，增强灰度对比。
3. 使用正脸 cascade 检测正脸。
4. 使用侧脸 cascade 检测侧脸。
5. 将图像水平翻转后再次使用侧脸 cascade，补充检测另一方向的侧脸。
6. 如果检测到多个人脸，按“面积大且更靠近图像中心”的评分选择主脸。
7. 以主脸框中心为裁剪中心，将人脸框放大为正方形区域。
8. 当前默认 `face_scale=2.2`，即裁剪边长约为 `max(face_width, face_height) × 2.2`。
9. 裁剪区域超出图像边界时自动截断到图像内部。
10. 如果没有检测到任何人脸，则跳过该帧。

相关参数：

```powershell
python detection/data_prepross.py `
  --crop-subject `
  --face-scale 2.2 `
  --min-face-size 40 `
  --candidate-frame-multiplier 3 `
  --image-ext .jpg `
  --overwrite
```

参数含义：

- `--face-scale`：人脸框放大比例，当前默认 `2.2`。
- `--min-face-size`：Haar 检测的最小人脸尺寸，当前默认 `40` 像素。
- `--candidate-frame-multiplier`：扩展候选帧倍数，当前默认 `3`。

如果生成后发现少量图片质量不符合要求，可以直接删除。`train.py` 会跳过列表中缺失的图片并打印 warning。但大量删除某一类图片会改变类别分布，训练前需要检查 class counts。

## 3. Backbone 下载

当前 backbone 目录为：

```text
detection/model/backbone/clip-vit-large-patch14
```

当前目录中应至少包含：

```text
config.json
preprocessor_config.json
pytorch_model.bin 或 model.safetensors
README.md
```

### 3.1 使用国内镜像源下载

如果可以使用 Hugging Face 国内镜像，推荐设置 `HF_ENDPOINT` 后调用 `snapshot_download`：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='openai/clip-vit-large-patch14', local_dir='detection/model/backbone/clip-vit-large-patch14', local_dir_use_symlinks=False, resume_download=True)"
```

### 3.2 使用 snapshot_download 直接下载

网络可以直连 Hugging Face 时使用：

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='openai/clip-vit-large-patch14', local_dir='detection/model/backbone/clip-vit-large-patch14', local_dir_use_symlinks=False, resume_download=True)"
```
## 4. 环境依赖

建议先激活课程环境（由于环境兼容问题使用 python=3.8.20）：

```powershell
conda activate course_AISA
```

安装项目依赖：

```powershell
pip install -r detection/requirements.txt
```

CLIP 训练额外依赖：

```powershell
python -m pip install "transformers==4.30.2" "huggingface_hub>=0.14.1,<1.0" "safetensors>=0.3.1" matplotlib openpyxl
```

`torch` 和 `torchvision` 需要与本机 CUDA 版本匹配。如果默认安装不能使用 GPU，请按 PyTorch 官方指令安装对应 CUDA 版本。

## 5. 开启训练

在项目根目录运行：

```powershell
python detection/train.py `
  --train-root detection/dataset/Celeb `
  --val-root detection/dataset/ucas_val `
  --backbone-root detection/model/backbone `
  --offline `
  --epochs 10 `
  --batch-size 8
```

训练默认设置：

- Backbone：`openai/clip-vit-large-patch14`
- 输入尺寸：`224 × 224`
- Backbone 参数：冻结
- 可训练参数：一个二分类全连接层
- 全连接层结构：`Dropout(p=0.1) + Linear(1024, 1)`
- 损失函数：`BCEWithLogitsLoss`
- 类别不平衡处理：默认启用正类权重
- 最优模型选择：验证集 AUC 最高
- 训练集读取顺序：每个 epoch 随机打乱
- 随机种子：默认 `--seed 42`
- 图像归一化：使用 CLIP 官方 mean/std

恢复训练：

```powershell
python detection/train.py `
  --offline `
  --resume-checkpoint detection/model/clip_vit_large_patch14_fc_latest.pt `
  --epochs 10 `
  --batch-size 8
```

## 6. 数据增强

默认不启用增强。启用增强：

```powershell
python detection/train.py --offline --augment --epochs 10 --batch-size 8
```

启用 `--augment` 后，仅训练集增强，验证集不增强：

- `RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1))`
- JPEG 压缩模拟概率：`0.5`
- JPEG quality 随机范围：`[50, 95]`

这些参数较保守，因为输入已经是人脸裁剪图。过强裁剪可能切掉伪造痕迹；适度 JPEG 压缩可以提升模型对压缩图片的鲁棒性。

## 7. 训练产物

模型权重：

```text
detection/model/clip_vit_large_patch14_fc_best.pt
detection/model/clip_vit_large_patch14_fc_latest.pt
```

训练日志与可视化：

```text
detection/results/clip_fc_history.csv
detection/results/clip_fc_history.json
detection/results/clip_fc_training_curves.png
```

`best.pt` 按验证集 AUC 选择，通常用于最终推理。

## 8. 推理

在测试集上推理：

```powershell
python detection/inference.py `
  --your-team-name imecas `
  --data-folder detection/dataset/UCAS_AIAS-test1 `
  --model-type clip_fc `
  --model-weights detection/model/clip_vit_large_patch14_fc_best.pt `
  --backbone-dir detection/model/backbone/clip-vit-large-patch14 `
  --result-path detection/results
```

输出：

```text
detection/results/imecas.xlsx
```

## 9. 使用 evaluate.py 评估

`evaluate.py` 评估的是 `inference.py` 生成的 xlsx 文件，不直接读取训练日志。本文档统一使用 `imecas`，因此推理输出文件为 `imecas.xlsx`。

以 UCAS 验证集为例：

```powershell
mkdir detection/results/imecas
copy detection/dataset/UCAS_AIAS-val/val_gts.xlsx detection/results/imecas/gts.xlsx
```

生成验证集预测。这里要使用原始 `UCAS_AIAS-val` 目录，因为 `inference.py` 使用项目提供的 `FolderDataset`，需要 `img_list.txt` 和 `face_info.txt`：

```powershell
python detection/inference.py `
  --your-team-name imecas `
  --data-folder detection/dataset/UCAS_AIAS-val `
  --model-type clip_fc `
  --model-weights detection/model/clip_vit_large_patch14_fc_best.pt `
  --backbone-dir detection/model/backbone/clip-vit-large-patch14 `
  --result-path detection/results/imecas
```

运行评估：

```powershell
python detection/evaluate.py --submit-path detection/results/imecas
```

输出：

```text
detection/results/imecas/LeaderBoard.xlsx
```

其中：

- `AUC`：ROC-AUC。
- `Time`：平均每张图片推理耗时。

## 10. 常见问题

如果 `train.py` 打印 skipped missing images，说明列表文件中存在已删除或移动的图片。少量跳过通常可以接受；大量跳过需要重新生成列表或检查数据集完整性。

如果训练集类别数量差异很大，AUC 和泛化性能可能不稳定。训练开始时会打印 `{0: real_count, 1: fake_count}`，需要确认两类数量没有异常失衡。

如果 backbone 已经下载完成，使用 `--offline`，避免训练开始时访问网络。
