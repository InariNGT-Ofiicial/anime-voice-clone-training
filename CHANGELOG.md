# 变更记录

版本号跟 `SKILL.md` frontmatter 的 `version` 字段一致。破坏性变更（训练参数、输出路径、CLI 语义）进主版本号。

## 2.0.0 — 2026-10-25

新增 GPT-SoVITS v5（`v5dev` / `v5turbo`）与 v4 支持，训练驱动按版本分派。

### 新增

- `train_sovits.py --version v2|v2Pro|v2ProPlus|v4|v5dev|v5turbo`：版本 → 底模 / 训练脚本 / 输出目录一张表决定（`PROFILES`）。
- `train_sovits.py --stage check` 新增底模预检：缺哪个报哪个绝对路径；`v3` 因官方未发布 `s2Gv3.pth` 直接拒绝并列出可用版本。
- `infer_tts.py --version`：作为**断言**校验上游按权重头部识别出的 `model_version`，不符即以退出码 1 终止且不产出音频。
- `infer_tts.py --sample-steps / --cfg-rate / --speed`：暴露 v3+ 扩散采样参数，默认值与上游一致（v5turbo 4 步、v3/v5dev 32 步、v5dev cfg 1.30）。
- 推理 JSON 元数据新增 `requested_version`、`upstream_language_family`、`upstream_model_version`、`lora`、`sample_steps`、`cfg_rate`、`speed`。
- `run_pipeline.py --version` 透传到训练驱动。
- `SKILL.md` 增加版本选择表、采样参数表、v5 已知坑与实测基线。

### 变更

- v4/v5 训练改走 `s2_train_v3_lora.py`（LoRA rank 32，只挂 `cfm`，不加载 `pretrained_s2D`），输出落到 `SoVITS_weights_<version>/`，权重约 75 MB。
- 实验 `dataset-manifest.json` 增加 `version` 字段；**同一实验名跨版本复用直接拒绝**（语义 token 依赖 SoVITS 底模）。
- 1C 语义预处理改用目标版本底模抽取。
- 训练超参支持环境变量覆盖：`GSV_S2_BATCH`、`GSV_S2_EPOCHS`、`GSV_S2_SAVE_EVERY`、`GSV_S1_BATCH`、`GSV_S1_EPOCHS`、`GSV_S1_SAVE_EVERY`、`GSV_LORA_RANK`。
- 默认版本仍为 `v2`，既有调用不带 `--version` 时行为与 1.x 一致。

### 修复

- 子进程内底模缺失时不再抛 `KeyError` / `FileNotFoundError` 这类无法定位的错，改为预检阶段带路径提示退出。
- 训练日志目录按版本与 LoRA rank 命名，避免与旧实验的 checkpoint 目录互相覆盖。

### 实测（本机 8 GB，单句 seed 7 同参考）

- v5dev 零样本 0.8140 / v5turbo 零样本 0.7832 / v2ProPlus 微调 e8 0.7835 / v5turbo LoRA 1 epoch 0.6444（cam++ vs 真人质心；真人留一法上限中位 0.7867）。
- v5 底模三件 SHA-256 与官方 HF 一致。
- 详见 `SKILL.md` §实测基线；单句样本不外推。

## 1.0.0 — 之前

GPT-SoVITS v2 数据集构建、显式实验训练与短句配音验证。无版本号记录。
