"""
Dataset builder — follows Stuart "Roly" Naylor's recipe
(github.com/rolyantrauts/wakeword_dataset: add_noise.py / make_noise.py).

Key differences from the round-3 builder (which caused the live failure):
  * Speech peak is RANDOMIZED to 0.65-0.95 per clip (NOT fixed 0.99).
    -> loudness carries no information, model becomes level-tolerant.
  * Noise is DSP-washed (DC removal + 50 Hz high-pass), randomized to peak
    0.0-0.3, and mixed ADDITIVELY (kept quiet so phonetics aren't swamped).
  * The NOISE class sits in the SAME loudness range as speech
    (70% peak 0.65-0.95, 30% peak 0.0-0.3).
  * RIR/reverb is OFF by default (light, low-prob if enabled) — heavy RIR
    makes a "blurry vague dataset" per Roly.

Classes: hey_tara / unknown (adversarial near-miss + LibriSpeech) / noise.
Output tree: <out>/{training,validation,testing}/{hey_tara,unknown,noise}/*.wav
All clips: 1.4 s, 16 kHz, mono, PCM_16.
"""
import os, glob, argparse, random
import numpy as np
import soundfile as sf
import multiprocessing as mp
from scipy.signal import butter, lfilter

SR = 16000
TARGET = int(1.4 * SR)              # 22400
RAW = "/home/cravv/openWakeWord/data/clips"
MUSAN = "/home/cravv/openWakeWord/augmentation_data/backgrounds_musan"
RIRS = "/home/cravv/openWakeWord/augmentation_data/rirs"
LIBRI = "/home/cravv/openWakeWord/librispeech"

_HP_B, _HP_A = butter(2, 50.0 / (SR / 2.0), btype="high")   # 50 Hz high-pass

# per-worker caches (filled by _init)
_NOISE_CACHE = []
_RIR_CACHE = []
_RNG = None


def load_mono(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        # cheap linear resample
        n = int(round(len(a) * SR / sr))
        a = np.interp(np.linspace(0, len(a), n, endpoint=False), np.arange(len(a)), a).astype(np.float32)
    return a


def normalize_peak(w, target):
    p = float(np.abs(w).max())
    return (w / p * target).astype(np.float32) if p > 1e-6 else w


def wash(noise):
    """DC-offset removal + 50 Hz high-pass (Roly's noise DSP)."""
    noise = noise - noise.mean()
    return lfilter(_HP_B, _HP_A, noise).astype(np.float32)


def rand_noise_chunk(rng):
    n = _NOISE_CACHE[rng.integers(len(_NOISE_CACHE))]
    if len(n) <= TARGET:
        out = np.zeros(TARGET, dtype=np.float32)
        out[: len(n)] = n
        return out
    off = rng.integers(0, len(n) - TARGET)
    return n[off : off + TARGET].copy()


def place_on_canvas(raw, rng):
    canvas = np.zeros(TARGET, dtype=np.float32)
    if len(raw) >= TARGET:
        off = rng.integers(0, len(raw) - TARGET + 1)
        canvas[:] = raw[off : off + TARGET]
    else:
        off = rng.integers(0, TARGET - len(raw) + 1)
        canvas[off : off + len(raw)] = raw
    return canvas


def aug_speech(raw, rng, rir_prob, bg_prob):
    canvas = place_on_canvas(raw, rng)
    # optional LIGHT reverb (off by default)
    if rir_prob > 0 and _RIR_CACHE and rng.random() < rir_prob:
        rir = _RIR_CACHE[rng.integers(len(_RIR_CACHE))]
        wet = np.convolve(canvas, rir)[int(np.argmax(np.abs(rir))):]
        canvas = wet[:TARGET] if len(wet) >= TARGET else np.pad(wet, (0, TARGET - len(wet)))
        canvas = canvas.astype(np.float32)
    # randomize speech loudness 0.65-0.95  (THE level-invariance fix)
    canvas = normalize_peak(canvas, rng.uniform(0.65, 0.95))
    # additive washed noise at peak 0.0-0.3 (some clips kept clean)
    if rng.random() < bg_prob:
        noise = wash(rand_noise_chunk(rng))
        noise = normalize_peak(noise, rng.uniform(0.0, 0.3))
        canvas = canvas + noise
    return np.clip(canvas, -0.99, 0.99).astype(np.float32)


def make_noise(seg, rng):
    seg = wash(seg)
    target = rng.uniform(0.65, 0.95) if rng.random() < 0.70 else rng.uniform(0.0, 0.3)
    return np.clip(normalize_peak(seg, target), -0.99, 0.99).astype(np.float32)


# ---- workers ----
def _init(noise_paths, rir_paths, n_noise_cache, use_rir, seed0):
    global _NOISE_CACHE, _RIR_CACHE, _RNG
    rng = np.random.default_rng(seed0 + os.getpid())
    _RNG = rng
    pick = rng.choice(len(noise_paths), size=min(n_noise_cache, len(noise_paths)), replace=False)
    for i in pick:
        try:
            _NOISE_CACHE.append(load_mono(noise_paths[i]))
        except Exception:
            pass
    if use_rir and rir_paths:
        rpick = rng.choice(len(rir_paths), size=min(200, len(rir_paths)), replace=False)
        for i in rpick:
            try:
                r = load_mono(rir_paths[i]); r = r / (np.abs(r).max() + 1e-9)
                _RIR_CACHE.append(r.astype(np.float32))
            except Exception:
                pass


def _speech_task(t):
    src, dst, seed, chunk_off, rir_prob, bg_prob = t
    try:
        a = load_mono(src)
        if chunk_off is not None:
            a = a[chunk_off : chunk_off + TARGET]
        rng = np.random.default_rng(seed)
        out = aug_speech(a, rng, rir_prob, bg_prob)
        sf.write(dst, out, SR, subtype="PCM_16")
        return 1
    except Exception as e:
        return f"ERR {src}: {e}"


def _noise_task(t):
    src, dst, seed, chunk_off = t
    try:
        a = load_mono(src)
        seg = a[chunk_off : chunk_off + TARGET] if chunk_off is not None else a
        if len(seg) < TARGET:
            seg = np.pad(seg, (0, TARGET - len(seg)))
        rng = np.random.default_rng(seed)
        out = make_noise(seg, rng)
        sf.write(dst, out, SR, subtype="PCM_16")
        return 1
    except Exception as e:
        return f"ERR {src}: {e}"


# ---- planning ----
def split_files(files, rng, val=0.1, test=0.1):
    files = files[:]; rng.shuffle(files)
    n = len(files); nt = int(n * test); nv = int(n * val)
    return {"testing": files[:nt], "validation": files[nt:nt+nv], "training": files[nt+nv:]}


def plan_clip_files(srcfiles, n_target, split, cls, out, prefix, seedbase, is_noise, rir_prob, bg_prob):
    """One short file -> one clip. Returns list of tasks."""
    tasks = []
    odir = os.path.join(out, split, cls); os.makedirs(odir, exist_ok=True)
    for i in range(n_target):
        src = srcfiles[i % len(srcfiles)]
        dst = os.path.join(odir, f"{prefix}_{i:06d}.wav")
        seed = seedbase + i
        if is_noise:
            tasks.append((src, dst, seed, None))
        else:
            tasks.append((src, dst, seed, None, rir_prob, bg_prob))
    return tasks


def plan_slice_files(srcfiles, n_target, split, cls, out, prefix, seedbase, is_noise, rir_prob, bg_prob):
    """Long files -> multiple 1.4s slices until n_target reached."""
    tasks = []
    odir = os.path.join(out, split, cls); os.makedirs(odir, exist_ok=True)
    made = 0; fi = 0
    while made < n_target and srcfiles:
        src = srcfiles[fi % len(srcfiles)]; fi += 1
        try:
            info = sf.info(src); n = int(info.frames * SR / info.samplerate)
        except Exception:
            continue
        nch = max(1, n // TARGET)
        for c in range(nch):
            if made >= n_target:
                break
            off = c * TARGET
            dst = os.path.join(odir, f"{prefix}_{made:06d}.wav")
            seed = seedbase + made
            if is_noise:
                tasks.append((src, dst, seed, off))
            else:
                tasks.append((src, dst, seed, off, rir_prob, bg_prob))
            made += 1
        if fi > len(srcfiles) * 50:   # safety
            break
    return tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/home/cravv/bcresnet/hey_tara_dataset")
    p.add_argument("--n_pos", type=int, default=60000)
    p.add_argument("--n_adv", type=int, default=35000)
    p.add_argument("--n_libri", type=int, default=15000)
    p.add_argument("--n_noise", type=int, default=30000)
    p.add_argument("--val_frac", type=float, default=0.10)
    p.add_argument("--n_test_pos", type=int, default=4000)
    p.add_argument("--n_test_adv", type=int, default=2500)
    p.add_argument("--n_test_libri", type=int, default=1000)
    p.add_argument("--n_test_noise", type=int, default=2000)
    p.add_argument("--rir_prob", type=float, default=0.0, help="light reverb prob (Roly: off/low)")
    p.add_argument("--bg_prob", type=float, default=0.85, help="prob of mixing noise (else clean)")
    p.add_argument("--noise_cache", type=int, default=300)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="DRY RUN: cap total clips for a quick test")
    args = p.parse_args()

    rng = random.Random(args.seed)
    pos_tr = glob.glob(f"{RAW}/positive_train/*.wav")
    pos_te = glob.glob(f"{RAW}/positive_test/*.wav")
    adv_tr = glob.glob(f"{RAW}/negative_train/*.wav")
    adv_te = glob.glob(f"{RAW}/negative_test/*.wav")
    libri = glob.glob(f"{LIBRI}/**/*.flac", recursive=True)
    musan = glob.glob(f"{MUSAN}/*.wav")
    rng.shuffle(pos_tr); rng.shuffle(pos_te); rng.shuffle(adv_tr); rng.shuffle(adv_te)
    print(f"sources: pos_tr={len(pos_tr)} pos_te={len(pos_te)} adv_tr={len(adv_tr)} "
          f"adv_te={len(adv_te)} libri={len(libri)} musan={len(musan)}")

    libri_split = split_files(libri, rng, args.val_frac, 0.1)
    musan_split = split_files(musan, rng, args.val_frac, 0.1)

    val_pos = int(args.n_pos * args.val_frac)
    val_adv = int(args.n_adv * args.val_frac)
    val_libri = int(args.n_libri * args.val_frac)
    val_noise = int(args.n_noise * args.val_frac)

    speech_tasks, noise_tasks = [], []
    R, B = args.rir_prob, args.bg_prob

    # hey_tara (positives)
    speech_tasks += plan_clip_files(pos_tr[:args.n_pos], args.n_pos, "training", "hey_tara", args.out, "pos", 1_000_000, False, R, B)
    speech_tasks += plan_clip_files(pos_tr[args.n_pos:args.n_pos+val_pos] or pos_tr, val_pos, "validation", "hey_tara", args.out, "pos", 1_100_000, False, R, B)
    speech_tasks += plan_clip_files(pos_te, args.n_test_pos, "testing", "hey_tara", args.out, "pos", 1_200_000, False, R, B)

    # unknown = adversarial near-miss + librispeech
    speech_tasks += plan_clip_files(adv_tr[:args.n_adv], args.n_adv, "training", "unknown", args.out, "adv", 2_000_000, False, R, B)
    speech_tasks += plan_clip_files(adv_tr[args.n_adv:args.n_adv+val_adv] or adv_tr, val_adv, "validation", "unknown", args.out, "adv", 2_100_000, False, R, B)
    speech_tasks += plan_clip_files(adv_te, args.n_test_adv, "testing", "unknown", args.out, "adv", 2_200_000, False, R, B)
    speech_tasks += plan_slice_files(libri_split["training"], args.n_libri, "training", "unknown", args.out, "libri", 2_300_000, False, R, B)
    speech_tasks += plan_slice_files(libri_split["validation"], val_libri, "validation", "unknown", args.out, "libri", 2_400_000, False, R, B)
    speech_tasks += plan_slice_files(libri_split["testing"], args.n_test_libri, "testing", "unknown", args.out, "libri", 2_500_000, False, R, B)

    # noise class
    noise_tasks += plan_slice_files(musan_split["training"], args.n_noise, "training", "noise", args.out, "noise", 3_000_000, True, R, B)
    noise_tasks += plan_slice_files(musan_split["validation"], val_noise, "validation", "noise", args.out, "noise", 3_100_000, True, R, B)
    noise_tasks += plan_slice_files(musan_split["testing"], args.n_test_noise, "testing", "noise", args.out, "noise", 3_200_000, True, R, B)

    if args.limit:
        speech_tasks = speech_tasks[: args.limit]
        noise_tasks = noise_tasks[: max(1, args.limit // 4)]
        print(f"DRY RUN limit -> speech={len(speech_tasks)} noise={len(noise_tasks)}")

    print(f"planned: speech={len(speech_tasks)} noise={len(noise_tasks)} total={len(speech_tasks)+len(noise_tasks)}")

    init_args = (musan, glob.glob(f"{RIRS}/*.wav"), args.noise_cache, args.rir_prob > 0, args.seed)
    ok = 0; errs = []
    with mp.Pool(args.workers, initializer=_init, initargs=init_args) as pool:
        for i, r in enumerate(pool.imap_unordered(_speech_task, speech_tasks, chunksize=128)):
            ok += (r == 1) or errs.append(r) or 0
            if (i + 1) % 20000 == 0: print(f"  speech {i+1}/{len(speech_tasks)}")
        for i, r in enumerate(pool.imap_unordered(_noise_task, noise_tasks, chunksize=128)):
            ok += (r == 1) or errs.append(r) or 0
            if (i + 1) % 20000 == 0: print(f"  noise {i+1}/{len(noise_tasks)}")
    print(f"DONE ok={ok} errors={len(errs)}")
    for e in errs[:10]: print("  ", e)


if __name__ == "__main__":
    main()
