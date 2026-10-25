#!/usr/bin/env python
"""Synthesize one utterance with explicitly selected local GPT-SoVITS weights.

Version handling: upstream (`inference_webui.change_sovits_weights`) re-detects the
version from the SoVITS checkpoint header and overwrites the module global
`model_version`. `--version` therefore acts as an assertion, not a switch: pass it
to fail fast when the checkpoint is not what you think it is. Default `auto` skips
the assertion and records whatever upstream detected.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

VERSIONS = ['v1', 'v2', 'v2Pro', 'v2ProPlus', 'v3', 'v4', 'v5dev', 'v5turbo']
# Mirrors inference_webui.get_tts_wav defaults; keep in sync with upstream.
STEPS_BY_VERSION = {'v5turbo': 4, 'v3': 32, 'v5dev': 32}
CFG_BY_VERSION = {'v5dev': 1.30}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guess_version(path):
    """Best-effort label from the filename; used only to seed env before upstream re-detects."""
    name = Path(path).name.lower()
    for tag, label in (('v5turbo', 'v5turbo'), ('v5dev', 'v5dev'), ('v2proplus', 'v2ProPlus'),
                       ('v2pro', 'v2Pro'), ('v4', 'v4'), ('v3', 'v3')):
        if tag in name:
            return label
    return 'v2'


@contextmanager
def preserve_weight_selection(root):
    """Upstream persists its last selection even during library inference."""
    path = root / 'weight.json'
    original = path.read_bytes() if path.exists() else None
    try:
        yield
    finally:
        if original is None:
            if path.exists(): path.unlink()
        elif path.read_bytes() != original:
            path.write_bytes(original)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.environ.get('GSV_ROOT'), type=Path)
    ap.add_argument('--sovits', required=True, type=Path)
    ap.add_argument('--gpt', required=True, type=Path)
    ap.add_argument('--ref', required=True, type=Path)
    ap.add_argument('--prompt-text', required=True)
    ap.add_argument('--text', required=True)
    ap.add_argument('--lang', choices=['ja', 'zh', 'en'], default='ja')
    ap.add_argument('--prompt-lang', choices=['ja', 'zh', 'en'], default='ja')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    ap.add_argument('--version', choices=['auto'] + VERSIONS, default='auto',
                    help='assert the SoVITS version; auto records what upstream detects')
    ap.add_argument('--sample-steps', type=int, default=None,
                    help='diffusion steps; upstream default is 4 for v5turbo, 32 for v3/v5dev, 8 otherwise')
    ap.add_argument('--cfg-rate', type=float, default=None,
                    help='CFM guidance rate; upstream default is 1.30 for v5dev, 0.0 otherwise')
    ap.add_argument('--speed', type=float, default=1.0, help='speech rate multiplier, 1.0 = original')
    a = ap.parse_args()
    if not a.root: ap.error('--root/GSV_ROOT is required')
    a.root = a.root.resolve()
    for field in ['sovits', 'gpt', 'ref']:
        p = getattr(a, field).resolve()
        if not p.is_file(): ap.error(f'missing {field}: {p}')
        setattr(a, field, p)
    if a.sample_steps is not None and not 1 <= a.sample_steps <= 100:
        ap.error('--sample-steps must be within 1..100')
    if a.speed <= 0: ap.error('--speed must be positive')
    out = a.out.resolve()
    if out.exists() or out.with_suffix('.json').exists():
        ap.error('output exists; choose a fresh --out')
    # Some portable runtimes import torch during Python startup. Hide CUDA before
    # that initialization, and also set the upstream-specific override variable.
    if a.device == 'cpu' and os.environ.get('ANIME_CPU_BOOTSTRAPPED') != '1':
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', _CUDA_VISIBLE_DEVICES='-1',
                   is_half='False', ANIME_CPU_BOOTSTRAPPED='1')
        raise SystemExit(subprocess.call([sys.executable, *sys.argv], env=env))
    import soundfile as sf
    duration = sf.info(a.ref).duration
    if not 3 <= duration <= 10: ap.error('reference must be 3–10 seconds')
    seeded = a.version if a.version != 'auto' else guess_version(a.sovits)
    os.environ.update(version=seeded, gpt_path=str(a.gpt), sovits_path=str(a.sovits))
    if a.device == 'cpu':
        os.environ.update(CUDA_VISIBLE_DEVICES='-1', _CUDA_VISIBLE_DEVICES='-1', is_half='False')
    sys.path.insert(0, str(a.root))
    os.chdir(a.root)
    import random
    import numpy as np
    import torch
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    with preserve_weight_selection(a.root):
        # Import the module (not the names) so the re-detected globals stay visible.
        import GPT_SoVITS.inference_webui as iw
        from tools.i18n.i18n import I18nAuto
        i18n = I18nAuto()
        iw.change_gpt_weights(gpt_path=str(a.gpt))
        # Some upstream versions implement this as a generator; exhaust it to load weights.
        changed = iw.change_sovits_weights(sovits_path=str(a.sovits))
        if hasattr(changed, '__next__'): list(changed)
        detected_version = getattr(iw, 'version', None)
        detected_model_version = getattr(iw, 'model_version', None)
        if a.version != 'auto' and detected_model_version != a.version:
            raise SystemExit(
                f'--version {a.version} does not match upstream detection '
                f'{detected_model_version!r} (language family {detected_version!r}); '
                f'checkpoint header and pretrained base disagree, or wrong file passed')
        effective_steps = a.sample_steps if a.sample_steps is not None else \
            STEPS_BY_VERSION.get(detected_model_version, 8)
        effective_cfg = a.cfg_rate if a.cfg_rate is not None else \
            CFG_BY_VERSION.get(detected_model_version, 0.0)
        langs = {'ja': '日文', 'zh': '中文', 'en': '英文'}
        result = list(iw.get_tts_wav(ref_wav_path=str(a.ref), prompt_text=a.prompt_text,
            prompt_language=i18n(langs[a.prompt_lang]), text=a.text,
            text_language=i18n(langs[a.lang]), top_p=1, temperature=1,
            sample_steps=effective_steps, cfg_rate=effective_cfg, speed=a.speed))
        if not result: raise SystemExit('synthesizer returned no audio')
        sr, audio = result[-1]
        if len(audio) == 0 or not np.isfinite(audio).all() or np.max(np.abs(audio)) == 0:
            raise SystemExit('invalid/silent output')
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, audio, sr)
    metadata = dict(text=a.text, lang=a.lang, sample_rate=sr, samples=len(audio),
        duration=len(audio) / sr, seed=a.seed, output_sha256=sha256(out),
        requested_version=a.version, upstream_language_family=detected_version,
        upstream_model_version=detected_model_version,
        lora=bool(getattr(iw, 'if_lora_v3', False)),
        sample_steps=effective_steps, cfg_rate=effective_cfg, speed=a.speed,
        gpt_sha256=sha256(a.gpt), sovits_sha256=sha256(a.sovits),
        reference_sha256=sha256(a.ref), reference_duration=duration,
        upstream_weight_selection_restored=True,
        torch=torch.__version__, cuda=torch.version.cuda,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        claim='technical synthesis smoke test; listening and transcription still required')
    out.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
