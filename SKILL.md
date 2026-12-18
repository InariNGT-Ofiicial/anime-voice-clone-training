---
name: anime-voice-clone-training
description: 从整集番剧正片分离干声、带标点 ASR、标点切句和声纹筛选构建 GPT-SoVITS 数据集，显式选择实验、底模版本与数据集训练，并用已有检查点短句配音验证。支持 v2/v2Pro/v2ProPlus/v4/v5dev/v5turbo；仅抽台词使用 anime-voice-line-extractor；不用于歌曲换声。
version: 2.0.0
---

# GPT-SoVITS 训练与配音

脚本在本技能 `scripts/`。使用已配置的 GPT-SoVITS Python；`GSV_ROOT` 指向上游工程，`GSV_PYTHON` 指向它的解释器。不要重装或与其它声音项目混装。与歌曲 DDSP 训练插件是不同项目。

## 版本选择

`--version` 决定底模、训练脚本、输出目录，推理侧由权重头部自动识别，不需要另配。

| `--version` | 底模 | 采样率 | 训练路径 | 本机状态 |
|---|---|---|---|---|
| `v2`（默认） | `gsv-v2final-pretrained/s2G2333k.pth` | 32 kHz | `s2_train.py` 全参 | 可用 |
| `v2Pro` / `v2ProPlus` | `v2Pro/s2Gv2Pro(Plus).pth` | 32 kHz | `s2_train.py` 全参 | 可用 |
| `v4` | `gsv-v4-pretrained/s2Gv4.pth` | 48 kHz | `s2_train_v3_lora.py` LoRA | 可用 |
| `v5dev` | `gsv-v5-pretrained/s2Gv5dev.pth` | 48 kHz | `s2_train_v3_lora.py` LoRA | 可用 |
| `v5turbo` | `gsv-v5-pretrained/s2Gv5turbo.pth` | 48 kHz | `s2_train_v3_lora.py` LoRA | 可用 |
| `v3` | `s2Gv3.pth` | 48 kHz | — | **底模缺失**，预检直接拒绝 |

`check` 会逐个核对底模是否存在，缺哪个报哪个路径。v5 底模不随官方包发布，需从 HF 单独取 `gsv-v5-pretrained/` 下三件（`s2Gv5dev.pth`、`s2Gv5turbo.pth`、`vocoder.pth`）。

## 数据路线

A 建立人工确认的角色参照。B 主路线是整集正片 → 整集 MSST 分离 → `asr_full.py` 整条对照 ASR → `asr_full2.py` 分块重注标点 ASR → `split_full.py` 标点切句/交叉校验 → `filter_speaker.py` 声纹筛选 → 人工校对 → 训练。

用 `run_pipeline.py --list-stages` 查看阶段。输入布局 `WORK/src/ep01.m4a`；必须提供每集明确的 `--keep ep01=0-900`。输出 `_full/raw/`、`_full/voc/<ep>/vocals.wav`、`_full/asr/`、`_full/out/wavs/` 与 `_full/out/ts/train.list`。可以 `--stages report` 只复用现有清单做报告，或用 `--from` 继续。`pipeline-status.json` 记录每次真实命令和状态；`--dry-run` 只证明命令规划。

声纹阶段必须指定 `--ref` 已确认的同人 WAV 目录。默认声纹阈值 0.55 是初始筛选值；F0 下限默认 0，可按声音特点显式调整。角色判断、标点和音频收尾都需要试听，不能用单个分数代替人工审核。

## 训练接口

必须显式设置 `GSV_EXP` 和 `GSV_TRAINSET`（或 `--exp` / `--trainset`）。没有旧项目的默认实验或数据路径。清单格式为 `绝对wav路径|角色|语言|文本`。

```powershell
& $env:GSV_PYTHON "$S/train_sovits.py" --stage check --exp character_v1 --trainset "$W/_full/out/ts" --version v5turbo
& $env:GSV_PYTHON "$S/train_sovits.py" --stage prep  --exp character_v1 --trainset "$W/_full/out/ts" --version v5turbo
# 仅在用户授权训练、已人工校对且 GPU 空闲后：
& $env:GSV_PYTHON "$S/train_sovits.py" --stage sovits --exp character_v1 --trainset "$W/_full/out/ts" --version v5turbo
& $env:GSV_PYTHON "$S/train_sovits.py" --stage gpt    --exp character_v1 --trainset "$W/_full/out/ts" --version v5turbo
```

`check` 只读校验、统计、打印数据指纹并核对底模；`list` 只生成 `gw_list.txt`，重名时生成唯一音频名，不调用模型。`prep` 才提取文本/BERT、HuBERT、semantic 特征。

`manifest` 记录 `version`：**同一实验不能跨版本复用**，因为语义 token 依赖 SoVITS 底模，混用等于污染特征。换版本必须换 `--exp`。数据/文本/音频变化同样使指纹不符。

`run_pipeline.py --stages train --exp character_v1 --trainset ... --train-stage list --version v5turbo` 会真实调用驱动并透传版本。

历史本地案例旧集 157 条与整集重建 291 条是两套数据，不自动继承。验证当前案例时应显式选择对应的实验和新集目录，不能从旧默认值猜测。

## 推理接口

```powershell
& $env:GSV_PYTHON "$S/infer_tts.py" --root $env:GSV_ROOT `
  --sovits MODEL.pth --gpt MODEL.ckpt --ref REF.wav `
  --prompt-text "参考原文" --text "新句子" --lang ja `
  --out NEW.wav --version v5turbo
```

`--version`（默认 `auto`）是**断言**不是开关：上游 `change_sovits_weights` 按权重头部重识别后覆盖全局 `model_version`，若与断言不符立即以非零码退出且不产出音频，用来拦住「以为在跑 A 版本、实际是 B」。

采样参数与上游默认：

| 参数 | 适用 | 默认 |
|---|---|---|
| `--sample-steps` | v3/v4/v5 扩散步数 | v5turbo 4；v3/v5dev 32；其余 8 |
| `--cfg-rate` | CFM 引导强度 | v5dev 1.30；其余 0.0 |
| `--speed` | 语速倍率 | 1.0 |

所有模型必须显式选择，参考音频 3–10 秒。输出原始 WAV 和同名 JSON（权重/参考/输出 SHA-256、采样率、种子、时长、`upstream_model_version`、实际 `sample_steps`/`cfg_rate`、`lora` 标记）。不覆盖已有输出。保留生成器原有气口与尾音，不自动裁剪或拼接。先检查 GPU 是否空闲；不能停止其它任务。

生成成功仅证明技术链路运行；还需逐句 ASR 和人工复听检查漏字、尾字、语种、音色。不能宣称「不可区分」「多少分钟稳定可用」或复用旧模型质量数字。不发布声音素材、模型、会话或凭据。

## 版本相关的坑

- **`upstream_language_family` 恒为 `v2` 是正常的**：v5 复用 v2 文本前端，上游 `version` 只区分 v1 与其他，真正版本看 `upstream_model_version`。
- **v5 抽语义会打印 `IncompatibleKeys(cfm.estimator.d_embed.time_mlp)`**：预期行为，v5 关掉了该 step embedding；token 长度分布与 v2 一致（中位 73 / 均值 91.4 / n=291）。
- **LoRA 权重约 75 MB**（全参的一半多），落在 `SoVITS_weights_<version>/<exp>_e<epoch>_s<step>_l<rank>.pth`；头部按 `model.version` 写 07/08，推理侧才能识别为 v5。
- **`s2_train_v3_lora.py` 只读 `pretrained_s2G`**，别在配置里写 `pretrained_s2D` 假装加载了判别器。
- **faster-whisper 回读报 `cublas64_12.dll not found`**：先 `os.add_dll_directory("<venv>/Lib/site-packages/torch/lib")` 再 `import torch`。本机 HF 不通，必须用本地快照 + `local_files_only=True`。

## 实测基线（本机 8 GB，单句、seed 7、同一参考）

| 模型 | 采样率 | 时长 | cam++ vs 真人质心 | ASR 回读 |
|---|---|---|---|---|
| v5dev 底模零样本 | 48 kHz | 5.36 s | **0.8140** | 全对 |
| v5turbo 底模零样本 | 48 kHz | 5.36 s | 0.7832 | 全对 |
| v2ProPlus 微调 e8 | 32 kHz | 5.74 s | 0.7835 | 1 处误听 |
| v5turbo LoRA 1 epoch | 48 kHz | 5.36 s | ⚠️ 0.6444 | 全对 |

真人同人留一法上限中位 0.7867。v5turbo 热态 RTF 0.42，首次含 CUDA graph 捕获约 3.7 s。**单句样本**，只能说明 v5 底模免微调已到微调级，不能外推成普适结论；正式交付仍要逐句 ASR + 复听。1 epoch LoRA 掉点有未剥离变量（仅训 SoVITS、GPT 侧未微调），不足以判定 v5 微调无效。

## 许可

本技能的原创脚本和配套文档采用 [MIT 许可证](LICENSE)。GPT-SoVITS 等上游项目遵循各自许可。番剧、录音、角色音色、数据集和模型权重的使用需另行取得授权。
