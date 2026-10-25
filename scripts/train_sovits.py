# -*- coding: utf-8 -*-
"""GPT-SoVITS 微调驱动：显式数据集、实验名、上游工程与底模版本。

用法：
    python train_sovits.py --stage prep      # 三段预处理（文本/BERT、HuBERT、semantic）
    python train_sovits.py --stage sovits    # SoVITS 训练
    python train_sovits.py --stage gpt       # GPT 训练
    python train_sovits.py --stage all
    python train_sovits.py --version v5turbo # 指定底模版本（默认 v2）

设计要点：
- 版本 -> 底模/配置/训练脚本/输出目录由 PROFILES 一张表决定，不再散落在代码里。
- v2 家族走 s2_train.py 全参训练；v3/v4/v5 家族走 s2_train_v3_lora.py（LoRA rank 32，
  只挂 cfm；不加载 pretrained_s2D）。
- v5 的微调权重头部由上游按 model.version 写入 07/08，推理侧据此自动识别，无需改推理代码。
- 采用 webui.py 的 open1abc / open1Ba / open1Bb 三条路径（环境变量传参、临时 config），
  不依赖 WebUI 界面，方便无人值守。
- 临时配置按实验名写到 TEMP，不改上游模板文件。质量与训练耗时须逐次实测。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import hashlib
import re
from pathlib import Path

ROOT = PY = EXP = EXP_DIR = TRAINSET = LIST = FLAT = TMP = ""
VERSION = "v2"
PROFILE = {}

# 底模清单：键为 --version 取值，相对路径以 GPT_SoVITS/pretrained_models 为根。
# v3 底模官方未随包发布（gsv-v4-pretrained 只有 s2Gv4.pth），故标记 missing，预检即拒绝。
PROFILES = {
    "v2": dict(s2g="gsv-v2final-pretrained/s2G2333k.pth",
               s2d="gsv-v2final-pretrained/s2D2333k.pth",
               s1="gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
               trainer="GPT_SoVITS/s2_train.py", lora=False,
               out="SoVITS_weights_v2", gpt_out="GPT_weights_v2"),
    "v2Pro": dict(s2g="v2Pro/s2Gv2Pro.pth", s2d="v2Pro/s2Dv2Pro.pth",
                  s1="gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
                  trainer="GPT_SoVITS/s2_train.py", lora=False,
                  out="SoVITS_weights_v2Pro", gpt_out="GPT_weights_v2Pro"),
    "v2ProPlus": dict(s2g="v2Pro/s2Gv2ProPlus.pth", s2d="v2Pro/s2Dv2ProPlus.pth",
                      s1="gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
                      trainer="GPT_SoVITS/s2_train.py", lora=False,
                      out="SoVITS_weights_v2ProPlus", gpt_out="GPT_weights_v2ProPlus"),
    "v3": dict(s2g="gsv-v4-pretrained/s2Gv3.pth", s2d=None, s1="s1v3.ckpt",
               trainer="GPT_SoVITS/s2_train_v3_lora.py", lora=True,
               out="SoVITS_weights_v3", gpt_out="GPT_weights_v3", missing=True),
    "v4": dict(s2g="gsv-v4-pretrained/s2Gv4.pth", s2d=None, s1="s1v3.ckpt",
               trainer="GPT_SoVITS/s2_train_v3_lora.py", lora=True,
               out="SoVITS_weights_v4", gpt_out="GPT_weights_v4"),
    "v5dev": dict(s2g="gsv-v5-pretrained/s2Gv5dev.pth", s2d=None, s1="s1v3.ckpt",
                  trainer="GPT_SoVITS/s2_train_v3_lora.py", lora=True,
                  out="SoVITS_weights_v5dev", gpt_out="GPT_weights_v5dev"),
    "v5turbo": dict(s2g="gsv-v5-pretrained/s2Gv5turbo.pth", s2d=None, s1="s1v3.ckpt",
                    trainer="GPT_SoVITS/s2_train_v3_lora.py", lora=True,
                    out="SoVITS_weights_v5turbo", gpt_out="GPT_weights_v5turbo"),
}

# 训练超参（8GB 显存 / 8 分钟数据）
S2_BATCH = int(os.environ.get("GSV_S2_BATCH", 6))
S2_EPOCHS = int(os.environ.get("GSV_S2_EPOCHS", 8))
S2_SAVE_EVERY = int(os.environ.get("GSV_S2_SAVE_EVERY", 4))
S1_BATCH = int(os.environ.get("GSV_S1_BATCH", 4))
S1_EPOCHS = int(os.environ.get("GSV_S1_EPOCHS", 15))
S1_SAVE_EVERY = int(os.environ.get("GSV_S1_SAVE_EVERY", 5))
LORA_RANK = int(os.environ.get("GSV_LORA_RANK", 32))


def log(msg):
    print(msg, flush=True)


def pretrained(rel):
    return str(Path(ROOT) / "GPT_SoVITS/pretrained_models" / rel)


def s2cfg():
    return str(Path(ROOT) / "GPT_SoVITS/configs/s2.json")


def run(script, env_extra, tag, extra=None):
    env = os.environ.copy()
    env.update({k: str(v) for k, v in env_extra.items()})
    cmd = [PY, "-s", script] + list(extra or [])
    log(f"[{tag}] {' '.join(os.path.basename(c) for c in cmd)}")
    p = subprocess.run(cmd, cwd=ROOT, env=env)
    if p.returncode != 0:
        raise SystemExit(f"[{tag}] 失败，返回码 {p.returncode}")


def preflight():
    """底模缺失要在这里失败，而不是在子进程里报 KeyError / FileNotFoundError。"""
    if PROFILE.get("missing"):
        raise SystemExit(
            f"--version {VERSION}: 本机没有该版本底模（{PROFILE['s2g']} 未随官方包发布）；"
            f"可用版本：v2 / v2Pro / v2ProPlus / v4 / v5dev / v5turbo")
    need = [PROFILE["s2g"], PROFILE["s1"]]
    if PROFILE.get("s2d"):
        need.append(PROFILE["s2d"])
    if PROFILE["lora"]:
        need.append("gsv-v4-pretrained/vocoder.pth" if PROFILE["s2g"].endswith("s2Gv4.pth")
                    else "gsv-v5-pretrained/vocoder.pth")
    missing = [n for n in need if not Path(pretrained(n)).is_file()]
    if missing:
        raise SystemExit("底模缺失（先补齐再训练）：\n  " + "\n  ".join(
            f"{n} -> {pretrained(n)}" for n in missing))


def dataset():
    src = Path(TRAINSET) / "train.list"
    rows = []
    digest = hashlib.sha256()
    for i, line in enumerate(src.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip(): continue
        parts = line.split("|", 3)
        if len(parts) != 4 or any(not x.strip() for x in parts) or '|' in parts[-1]:
            raise SystemExit(f"Invalid train.list row {i}")
        path, spk, lang, text = parts
        audio = Path(path)
        if not audio.is_absolute() or not audio.is_file():
            raise SystemExit(f"Row {i}: expected existing absolute audio path: {path}")
        content_hash = hashlib.sha256(audio.read_bytes()).hexdigest()
        digest.update((str(audio.resolve()) + "|" + content_hash + "|" + spk + "|" + lang + "|" + text + "\n").encode("utf8"))
        rows.append((audio, spk, lang, text, content_hash))
    if not rows: raise SystemExit("Empty train.list")
    return rows, digest.hexdigest()


def ensure_list():
    rows, fingerprint = dataset()
    names = [p.name.casefold() for p, _, _, _, _ in rows]
    need_flat = len(set(names)) != len(names)
    out_rows = []
    for index, (audio, spk, lang, text, content_hash) in enumerate(rows):
        if need_flat:
            # Index + path + content prevent cross-episode and stale-copy collisions.
            suffix = hashlib.sha256((str(audio.resolve()) + content_hash).encode("utf8")).hexdigest()[:16]
            dst = Path(FLAT) / f"{index:06d}_{suffix}{audio.suffix.lower()}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists(): shutil.copy2(audio, dst)
        else:
            dst = audio.resolve()
        out_rows.append(f"{dst.as_posix()}|{spk}|{lang}|{text}")
    Path(LIST).write_text("\n".join(out_rows) + "\n", encoding="utf8")
    log(f"[list] {len(out_rows)} rows; sha256={fingerprint}; output={LIST}")
    return len(out_rows)


def verify_experiment(create=False):
    rows, fingerprint = dataset()
    manifest = Path(EXP_DIR) / "dataset-manifest.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf8"))
        if recorded["sha256"] != fingerprint:
            raise SystemExit("Dataset changed: choose a NEW --exp; cached features cannot be reused")
        done = recorded.get("version")
        if done and done != VERSION:
            raise SystemExit(
                f"Experiment {EXP} was prepared for version {done}, not {VERSION}. "
                f"Cached semantic tokens depend on the SoVITS base; use a NEW --exp")
    elif Path(EXP_DIR).exists() and any(Path(EXP_DIR).iterdir()):
        raise SystemExit("Existing experiment has no dataset manifest; use a NEW --exp")
    elif create:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(dict(sha256=fingerprint, rows=len(rows),
                                            trainset=TRAINSET, version=VERSION),
                                       ensure_ascii=False, indent=2), encoding="utf8")
    else:
        raise SystemExit("Run --stage prep first in a fresh experiment")
    return len(rows)


def verify_features():
    n = verify_experiment()
    expected = {line.split("|", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
                for line in Path(LIST).read_text(encoding="utf8").splitlines() if line.strip()}
    for file, header in [("2-name2text.txt", False), ("6-name2semantic.tsv", True)]:
        lines = (Path(EXP_DIR) / file).read_text(encoding="utf8").splitlines()
        if header: lines = lines[1:]
        keys = [line.split("\t", 1)[0] for line in lines if line.strip()]
        if len(keys) != n or set(keys) != expected:
            raise SystemExit(f"Incomplete/colliding features: {file}: {len(keys)} / {n}")
    for folder in ["4-cnhubert", "5-wav32k"]:
        files = list((Path(EXP_DIR) / folder).iterdir())
        keys = {f.name.removesuffix(".pt") for f in files} if folder == "4-cnhubert" else {f.name for f in files}
        if not expected.issubset(keys):
            raise SystemExit(f"Incomplete features: {folder}")


def stage_prep():
    preflight()
    verify_experiment(create=True)
    n = ensure_list()
    os.makedirs(EXP_DIR, exist_ok=True)
    base = dict(
        inp_text=LIST, inp_wav_dir="", exp_name=EXP, opt_dir=EXP_DIR,
        i_part="0", all_parts="1", _CUDA_VISIBLE_DEVICES="0",
        is_half="True", version=VERSION,
    )

    # 1A 文本 → BERT 特征 → 2-name2text.txt
    p2 = os.path.join(EXP_DIR, "2-name2text.txt")
    if not (os.path.exists(p2) and os.path.getsize(p2) > 10):
        run("GPT_SoVITS/prepare_datasets/1-get-text.py",
            dict(base, bert_pretrained_dir=pretrained("chinese-roberta-wwm-ext-large")), "1A 文本+BERT")
        # 清理分片
        for f in os.listdir(EXP_DIR):
            if f.startswith("2-name2text-") and f != "2-name2text.txt":
                rows = open(os.path.join(EXP_DIR, f), encoding="utf-8").read().strip("\n").split("\n")
                with open(p2, "a", encoding="utf-8") as w:
                    w.write("\n".join(rows) + "\n")
                os.remove(os.path.join(EXP_DIR, f))
    log(f"[1A] {sum(1 for _ in open(p2, encoding='utf-8'))} 行")

    # 1B 32k 重采样 + HuBERT 特征
    p5 = os.path.join(EXP_DIR, "5-wav32k")
    if not (os.path.isdir(p5) and len(os.listdir(p5)) >= n * 0.98):
        run("GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py",
            dict(base, cnhubert_base_dir=pretrained("chinese-hubert-base")), "1B HuBERT")
    log(f"[1B] wav32k {len(os.listdir(p5))} / {n}，cnhubert {len(os.listdir(os.path.join(EXP_DIR, '4-cnhubert')))}")

    # 1C semantic token：v3+ 用目标版本 s2G 抽语义；v5 会打印
    # IncompatibleKeys(cfm.estimator.d_embed.time_mlp) —— 预期，v5 关掉了该 step embedding。
    p6 = os.path.join(EXP_DIR, "6-name2semantic.tsv")
    if not (os.path.exists(p6) and os.path.getsize(p6) > 31):
        run("GPT_SoVITS/prepare_datasets/3-get-semantic.py",
            dict(base, pretrained_s2G=pretrained(PROFILE["s2g"]), s2config_path=s2cfg()), "1C semantic")
        # 分片合并（与 webui open1abc 的 1C 收尾一致：表头 + 各分片）
        opt = ["item_name\tsemantic_audio"]
        for f in sorted(os.listdir(EXP_DIR)):
            if f.startswith("6-name2semantic-") and f.endswith(".tsv"):
                fp = os.path.join(EXP_DIR, f)
                opt += open(fp, encoding="utf-8").read().strip("\n").split("\n")
                os.remove(fp)
        with open(p6, "w", encoding="utf-8") as w:
            w.write("\n".join(opt) + "\n")
    log(f"[1C] semantic {sum(1 for _ in open(p6, encoding='utf-8')) - 1} 行")


def stage_sovits():
    preflight()
    verify_features()
    out_dir = str(Path(ROOT) / PROFILE["out"])
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(s2cfg(), encoding="utf-8"))
    cfg["data"]["exp_dir"] = cfg["s2_ckpt_dir"] = EXP_DIR
    cfg["save_weight_dir"] = out_dir
    cfg["name"] = EXP
    cfg["version"] = VERSION
    cfg["model"]["version"] = VERSION
    cfg["train"].update(
        batch_size=S2_BATCH, epochs=S2_EPOCHS, text_low_lr_rate=0.4,
        if_save_latest=True, if_save_every_weights=True,
        save_every_epoch=S2_SAVE_EVERY, gpu_numbers="0", grad_ckpt=True,
        pretrained_s2G=pretrained(PROFILE["s2g"]),
    )
    if PROFILE["lora"]:
        # s2_train_v3_lora 只读 pretrained_s2G；写 s2D 会误导人以为加载了判别器。
        cfg["train"].pop("pretrained_s2D", None)
        cfg["train"]["lora_rank"] = LORA_RANK
        log_dir = os.path.join(EXP_DIR, f"logs_s2_{VERSION}_lora_{LORA_RANK}")
    else:
        cfg["train"]["pretrained_s2D"] = pretrained(PROFILE["s2d"])
        cfg["train"]["lora_rank"] = LORA_RANK
        log_dir = os.path.join(EXP_DIR, f"logs_s2_{VERSION}")
    os.makedirs(log_dir, exist_ok=True)  # 父目录缺失会让 shutil.move 报 WinError 3
    tmp = os.path.join(TMP, f"_{EXP}_s2_{VERSION}.json")
    json.dump(cfg, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    log(f"[S2] version={VERSION} mode={'LoRA r%d' % LORA_RANK if PROFILE['lora'] else '全参'} "
        f"batch={S2_BATCH} epochs={S2_EPOCHS} → {out_dir}")
    run(PROFILE["trainer"], dict(_CUDA_VISIBLE_DEVICES="0", version=VERSION),
        "S2 训练", extra=["--config", tmp])


def stage_gpt():
    preflight()
    verify_features()
    import yaml
    cfg = yaml.load(open(os.path.join(ROOT, "GPT_SoVITS/configs/s1longer-v2.yaml"),
                         encoding="utf-8"), Loader=yaml.FullLoader)
    gpt_out = str(Path(ROOT) / PROFILE["gpt_out"])
    cfg["train"].update(
        batch_size=S1_BATCH, epochs=S1_EPOCHS,
        save_every_n_epoch=S1_SAVE_EVERY, if_save_every_weights=True,
        if_save_latest=True, if_dpo=False,
        half_weights_save_dir=gpt_out, exp_name=EXP,
    )
    cfg["pretrained_s1"] = pretrained(PROFILE["s1"])
    cfg["train_semantic_path"] = os.path.join(EXP_DIR, "6-name2semantic.tsv")
    cfg["train_phoneme_path"] = os.path.join(EXP_DIR, "2-name2text.txt")
    cfg["output_dir"] = os.path.join(EXP_DIR, f"logs_s1_{VERSION}")
    os.makedirs(cfg["output_dir"], exist_ok=True)
    os.makedirs(gpt_out, exist_ok=True)
    tmp = os.path.join(TMP, f"_{EXP}_s1_{VERSION}.yaml")
    yaml.dump(cfg, open(tmp, "w", encoding="utf-8"), default_flow_style=False, allow_unicode=True)
    log(f"[S1] version={VERSION} base={PROFILE['s1']} batch={S1_BATCH} epochs={S1_EPOCHS} → {gpt_out}")
    run("GPT_SoVITS/s1_train.py", dict(_CUDA_VISIBLE_DEVICES="0", hz="25hz"),
        "S1 训练", extra=["--config_file", tmp])


def report():
    log("=" * 56)
    for key in ("out", "gpt_out"):
        d = str(Path(ROOT) / PROFILE[key])
        if not os.path.isdir(d):
            continue
        hits = sorted(f for f in os.listdir(d) if EXP in f)
        log(f"{os.path.basename(d)}: {hits if hits else '（无）'}")
    sem = os.path.join(EXP_DIR, "6-name2semantic.tsv")
    if os.path.exists(sem):
        log(f"semantic 行数 {sum(1 for _ in open(sem, encoding='utf-8')) - 1}")


def main():
    global ROOT, PY, EXP, EXP_DIR, TRAINSET, LIST, FLAT, TMP, VERSION, PROFILE
    ap = argparse.ArgumentParser(description="GPT-SoVITS training; explicit data, experiment and version required")
    ap.add_argument("--root", default=os.environ.get("GSV_ROOT"))
    ap.add_argument("--python", default=os.environ.get("GSV_PYTHON", sys.executable))
    ap.add_argument("--exp", default=os.environ.get("GSV_EXP"))
    ap.add_argument("--trainset", default=os.environ.get("GSV_TRAINSET"))
    ap.add_argument("--version", default=os.environ.get("GSV_VERSION", "v2"), choices=sorted(PROFILES))
    ap.add_argument("--stage", default="all", choices=["check", "list", "prep", "sovits", "gpt", "all"])
    a = ap.parse_args()
    if not a.exp or not re.fullmatch(r"[A-Za-z0-9_-]+", a.exp): ap.error("explicit safe --exp/GSV_EXP is required")
    if not a.trainset: ap.error("explicit --trainset/GSV_TRAINSET is required")
    if not a.root: ap.error("--root/GSV_ROOT is required")
    ROOT = str(Path(a.root).resolve()); PY = str(Path(a.python).resolve()); EXP = a.exp
    VERSION = a.version; PROFILE = PROFILES[VERSION]
    EXP_DIR = str(Path(ROOT) / "logs" / EXP); TRAINSET = str(Path(a.trainset).resolve())
    LIST = str(Path(TRAINSET) / "gw_list.txt"); FLAT = str(Path(TRAINSET) / "gpt"); TMP = str(Path(ROOT) / "TEMP")
    rows, fingerprint = dataset()
    log(json.dumps(dict(stage=a.stage, experiment=EXP, version=VERSION, trainset=TRAINSET,
                        rows=len(rows), sha256=fingerprint), ensure_ascii=False))
    if a.stage == "check":
        preflight()
        log("[check] 底模齐备：" + ", ".join(
            n for n in [PROFILE["s2g"], PROFILE["s1"]] + ([PROFILE["s2d"]] if PROFILE.get("s2d") else [])))
        return
    if a.stage == "list": ensure_list(); return
    os.makedirs(TMP, exist_ok=True)
    if a.stage in ["prep", "all"]: stage_prep(); verify_features()
    if a.stage in ["sovits", "all"]: stage_sovits()
    if a.stage in ["gpt", "all"]: stage_gpt()
    report()


if __name__ == "__main__":
    main()
