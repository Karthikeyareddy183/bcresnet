#!/usr/bin/env python3
"""
generate_data.py  —  TTS clip generation for the "Hey Tara" wake-word dataset.

GENERATION ONLY (augmentation + feature extraction are separate later steps).

What it does
------------
- Reads voice_allocation.csv (who speaks), negative_phrases.yaml (what negatives say),
  config.yaml (all counts / speeds / engine settings).
- Builds per-engine "cells" (voice x speed [x phrase-category]) with target counts that
  give FULL coverage (every voice x every speed; negatives cover all categories at %).
- Runs the 5 engines as INDEPENDENT PARALLEL workers (one process each). One engine
  failing never stops the others.
- Each engine: a concurrency-capped pool of requests, exponential backoff on rate
  limits, saves 16 kHz mono 16-bit wavs, and appends one metadata row per clip to
  metadata_<engine>.csv. Stubborn failures go to failed_<engine>.csv and the worker
  keeps going.
- RESUMABLE by count: a clip "exists" if its wav is on disk. Re-running the script
  regenerates only the deficit per cell, so failures are retried automatically.
- At the end, per-engine metadata CSVs are merged into metadata.csv.

Run
---
  python generate_data.py                       # all engines
  python generate_data.py --engines sarvam,vits # subset
  python generate_data.py --dry-run             # just print the job plan
  python generate_data.py --merge-only          # only merge metadata_*.csv

API keys are read from .env (see .env.example).
"""

# ----------------------------------------------------------------------------
# 1. Imports  (install deps first:  pip install -r requirements.txt)
# ----------------------------------------------------------------------------
import argparse
import csv
import fcntl
import glob
import io
import math
import os
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from multiprocessing import Process, RLock
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from dotenv import load_dotenv
from scipy.signal import resample_poly
from tqdm import tqdm

load_dotenv(override=True)   # .env is the source of truth; beats any stale exported key

POSITIVE_TEXT_DEFAULT = "hey tara"
TARGET_SR = 16000
SEP = "__"  # filename field separator (none of our IDs contain it)

METADATA_FIELDS = [
    "filename", "engine", "split", "label", "voice_id", "gender", "accent",
    "speed_name", "speed_value", "text", "category", "sample_rate", "channels",
    "bit_depth", "duration_s", "attempts", "status", "created_at",
]


# ----------------------------------------------------------------------------
# 2. Audio helper — normalize any engine output to 16 kHz mono 16-bit wav
# ----------------------------------------------------------------------------
def save_wav_16k(samples: np.ndarray, sr: int, path: str) -> float:
    """Resample float32 mono samples to 16 kHz, write 16-bit PCM wav. Returns duration (s)."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:                       # stereo -> mono
        x = x.mean(axis=1)
    if sr != TARGET_SR:                  # resample with reduced ratio
        g = math.gcd(int(sr), TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, int(sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:                       # guard against clipping
        x = x / peak
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    # Atomic write: write to <path>.part then rename. A crash mid-write leaves a
    # *.part (ignored by resume's *.wav glob), never a truncated *.wav that resume
    # would miscount as complete. os.replace is atomic on the same filesystem.
    tmp = path + ".part"
    sf.write(tmp, pcm, TARGET_SR, subtype="PCM_16", format="WAV")  # .part ext -> must say format
    os.replace(tmp, path)
    return len(pcm) / TARGET_SR


def pcm_bytes_to_float(raw: bytes, dtype=np.int16) -> np.ndarray:
    return np.frombuffer(raw, dtype=dtype).astype(np.float32) / 32768.0


# ----------------------------------------------------------------------------
# 3. Engine adapters — uniform interface: generate(text, voice, speed) -> (float_mono, sr)
#    Each adapter lazily builds its client/model ONCE per process.
#    NOTE: SDK call shapes are best-effort; verify against the current SDK versions.
# ----------------------------------------------------------------------------
class BaseAdapter:
    name = "base"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._init_client()

    def _init_client(self):
        ...

    def generate(self, text: str, voice: str, speed):
        raise NotImplementedError


class SarvamAdapter(BaseAdapter):
    name = "sarvam"

    def _init_client(self):
        from sarvamai import SarvamAI
        key = os.environ["SARVAM_API_KEY"]
        self.client = SarvamAI(api_subscription_key=key)
        self.model = self.cfg.get("model", "bulbul:v3")
        self.lang = self.cfg.get("target_language_code", "en-IN")

    def generate(self, text, voice, speed):
        resp = self.client.text_to_speech.convert(
            text=text, model=self.model, speaker=voice,
            target_language_code=self.lang, pace=float(speed),
        )
        import base64
        # SDK returns base64 wav chunk(s) in resp.audios
        b64 = resp.audios[0] if hasattr(resp, "audios") else resp["audios"][0]
        data, sr = sf.read(io.BytesIO(base64.b64decode(b64)), dtype="float32")
        return data, sr


class ElevenLabsAdapter(BaseAdapter):
    name = "elevenlabs"

    def _init_client(self):
        from elevenlabs.client import ElevenLabs
        self.client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
        self.model = self.cfg.get("model", "eleven_multilingual_v2")

    def generate(self, text, voice, speed):
        # Request PCM at 16 kHz directly -> no resampling needed.
        stream = self.client.text_to_speech.convert(
            voice_id=voice, text=text, model_id=self.model,
            output_format="pcm_16000",
            voice_settings={"stability": 0.5, "similarity_boost": 0.75, "speed": float(speed)},
        )
        raw = b"".join(stream)
        return pcm_bytes_to_float(raw), 16000


class GeminiAdapter(BaseAdapter):
    name = "gemini"

    def _init_client(self):
        from google import genai
        self.genai = genai
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = self.cfg.get("model", "gemini-2.5-flash-preview-tts")
        # The TTS model needs the text framed as a spoken instruction, else it
        # tries to *answer* the text and returns no audio. ("Say the words:" is
        # the framing proven most reliable in prior runs.)
        self.prompt_template = self.cfg.get("prompt_template", "Say the words: {text}")

    def generate(self, text, voice, speed):
        from google.genai import types
        resp = self.client.models.generate_content(
            model=self.model, contents=self.prompt_template.format(text=text),
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                    )
                ),
            ),
        )
        # Gemini TTS intermittently returns an empty/filtered candidate
        # (finish_reason OTHER) with no audio -> raise so the worker's retry +
        # backoff handles it, and a permanent failure is parked & re-tried on re-run.
        cands = resp.candidates
        if not cands or not cands[0].content or not cands[0].content.parts:
            raise RuntimeError("gemini returned no audio (empty/filtered response)")
        raw = cands[0].content.parts[0].inline_data.data  # PCM s16le 24 kHz mono
        return pcm_bytes_to_float(raw), 24000


class PiperAdapter(BaseAdapter):
    name = "piper"

    def _init_client(self):
        from piper import PiperVoice, SynthesisConfig
        self._SynthesisConfig = SynthesisConfig
        model_path = self.cfg["model_path"]
        cfg_path = self.cfg.get("config_path", model_path + ".json")
        self.voice = PiperVoice.load(model_path, config_path=cfg_path)
        self.sr = self.voice.config.sample_rate

    def generate(self, text, voice, speed):
        syn = self._SynthesisConfig(speaker_id=int(voice), length_scale=float(speed))
        chunks = list(self.voice.synthesize(text, syn_config=syn))
        samples = np.concatenate([c.audio_float_array for c in chunks])
        sr = chunks[0].sample_rate if chunks else self.sr
        return samples.astype(np.float32), sr


class VitsAdapter(BaseAdapter):
    name = "vits"

    def _init_client(self):
        from TTS.api import TTS
        self.tts = TTS(self.cfg.get("model", "tts_models/en/vctk/vits"))
        self.sr = self.tts.synthesizer.output_sample_rate

    def generate(self, text, voice, speed):
        wav = self.tts.tts(text=text, speaker=voice, speed=float(speed))
        return np.asarray(wav, dtype=np.float32), self.sr


ADAPTERS = {
    "sarvam": SarvamAdapter, "elevenlabs": ElevenLabsAdapter,
    "gemini": GeminiAdapter, "piper": PiperAdapter, "vits": VitsAdapter,
}


# ----------------------------------------------------------------------------
# 4. Cell construction (the job plan)
# ----------------------------------------------------------------------------
@dataclass
class Cell:
    engine: str
    split: str          # positive | negative | eval
    label: str          # positive | negative
    voice: str
    gender: str
    accent: str
    speed_name: str
    speed_value: object  # float, or "natural" for gemini
    category: str        # "na" for positives, else cat name
    target: int


def distribute(total: int, nbins: int):
    """Split `total` across `nbins` as evenly as possible."""
    if nbins <= 0:
        return []
    base, rem = divmod(total, nbins)
    return [base + 1 if i < rem else base for i in range(nbins)]


def load_allocation(path: str):
    """engine -> assigned_to -> list[(voice, gender, accent)]"""
    alloc = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            eng = r["engine"].strip()
            alloc.setdefault(eng, {}).setdefault(r["assigned_to"].strip(), []).append(
                (r["voice_id"].strip(), r["gender"].strip(), r["accent"].strip())
            )
    return alloc


def speed_items(cfg_speeds: dict, engine: str):
    """Return [(speed_name, speed_value), ...] for an engine."""
    return list(cfg_speeds.get(engine, {"normal": 1.0}).items())


def build_positive_cells(engine, voices, speeds, count, split, config):
    cells = []
    flat = [((v, gd, ac), (sn, sv)) for (v, gd, ac) in voices for (sn, sv) in speeds]
    per = distribute(count, len(flat)) if flat else []
    for ((v, gd, ac), (sn, sv)), n in zip(flat, per):
        if n <= 0:
            continue
        cells.append(Cell(engine, split, "positive", v, gd, ac, sn, sv, "na", n))
    return cells


def build_negative_cells(engine, voices, speeds, count, categories, split):
    cells = []
    flat = [((v, gd, ac), (sn, sv)) for (v, gd, ac) in voices for (sn, sv) in speeds]
    for cat in categories:
        cat_count = round(count * float(cat["pct"]))
        per = distribute(cat_count, len(flat)) if flat else []
        for ((v, gd, ac), (sn, sv)), n in zip(flat, per):
            if n <= 0:
                continue
            cells.append(Cell(engine, split, "negative", v, gd, ac, sn, sv, cat["name"], n))
    return cells


def build_cells_for_engine(engine, config, alloc, categories):
    speeds = speed_items(config["speeds"], engine)
    counts = config["target_counts"][engine]
    eng_alloc = alloc.get(engine, {})
    pos_voices = eng_alloc.get("positive", [])
    neg_voices = eng_alloc.get("negative", [])
    eval_voices = eng_alloc.get("eval", [])

    cells = []
    cells += build_positive_cells(engine, pos_voices, speeds, counts["positive"], "positive", config)
    cells += build_negative_cells(engine, neg_voices, speeds, counts["negative"], categories, "negative")

    # eval: 50/50 positive / negative using the eval voices
    ev = counts.get("eval", 0)
    ev_pos, ev_neg = ev // 2, ev - ev // 2
    cells += build_positive_cells(engine, eval_voices, speeds, ev_pos, "eval", config)
    cells += build_negative_cells(engine, eval_voices, speeds, ev_neg, categories, "eval")
    return cells


# ----------------------------------------------------------------------------
# 5. Per-engine worker (runs in its own process)
# ----------------------------------------------------------------------------
def cell_prefix(c: Cell) -> str:
    """Self-describing filename prefix — also the resume key. existing_count globs
    it, so the filesystem alone tells how many clips a cell already has (robust:
    no dependency on metadata)."""
    return SEP.join([c.engine, c.split, c.label, c.voice, c.speed_name, c.category]) + SEP


def existing_count(clips_dir: Path, c: Cell) -> int:
    return len(glob.glob(str(clips_dir / c.split / (cell_prefix(c) + "*.wav"))))


class RateLimiter:
    """Thread-safe token bucket: paces API calls to at most `per_min` requests
    per minute, refilling continuously (matches Sarvam's own token-bucket model).
    Acquiring blocks until a token is available, so the worker never bursts past
    the plan's req/min limit and never triggers 429 backoff storms."""

    def __init__(self, per_min: float):
        self.rate = per_min / 60.0          # tokens added per second
        self.capacity = max(1.0, self.rate)  # tiny burst only -> strict pacing
        self.tokens = self.capacity
        self.ts = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self):
        while True:
            with self.lock:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.ts) * self.rate)
                self.ts = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
            time.sleep(wait)


def run_engine(engine, config, cells, categories, paths, position=0, tqdm_lock=None):
    """Generate all deficits for one engine. Isolated: exceptions here don't touch others."""
    if tqdm_lock is not None:        # share one lock so sibling bars don't garble
        tqdm.set_lock(tqdm_lock)
    out = Path(paths["output_dir"])
    clips_dir = out / "clips"
    meta_path = Path(paths["metadata_dir"]) / f"metadata_{engine}.csv"
    fail_path = Path(paths["failed_dir"]) / f"failed_{engine}.csv"
    for sp in ("positive", "negative", "eval"):
        (clips_dir / sp).mkdir(parents=True, exist_ok=True)
        for part in (clips_dir / sp).glob("*.part"):    # drop stale half-writes
            try:
                part.unlink()
            except OSError:
                pass

    eng_cfg = config["engines"].get(engine, {})
    concurrency = int(eng_cfg.get("concurrency", 4))
    # optional per-engine req/min throttle (token bucket). Set to the plan's
    # rate limit so the worker runs at the ceiling without tripping 429s.
    rate_per_min = float(eng_cfg.get("rate_limit_per_min", 0) or 0)
    rate_limiter = RateLimiter(rate_per_min) if rate_per_min > 0 else None
    retry_cfg = config.get("retry", {})
    max_attempts = int(retry_cfg.get("max_attempts", 5))
    backoff_base = float(retry_cfg.get("backoff_base_sec", 2))
    backoff_max = float(retry_cfg.get("max_backoff_sec", 60))
    pos_text = config.get("positive_text", POSITIVE_TEXT_DEFAULT)
    cat_phrases = {c["name"]: list(c["phrases"]) for c in categories}

    # CSV writers (thread-safe via lock); files opened append, header once.
    meta_lock, fail_lock = threading.Lock(), threading.Lock()
    new_meta = not meta_path.exists()
    meta_fh = open(meta_path, "a", newline="", encoding="utf-8")
    meta_w = csv.DictWriter(meta_fh, fieldnames=METADATA_FIELDS)
    if new_meta:
        meta_w.writeheader(); meta_fh.flush()
    new_fail = not fail_path.exists()
    fail_fh = open(fail_path, "a", newline="", encoding="utf-8")
    fail_w = csv.DictWriter(fail_fh, fieldnames=["engine", "split", "label", "voice",
                                                 "speed_name", "category", "text",
                                                 "error", "created_at"])
    if new_fail:
        fail_w.writeheader(); fail_fh.flush()

    # Build the adapter once (lazy client/model). If this fails, abort THIS engine only.
    try:
        adapter = ADAPTERS[engine](eng_cfg)
    except Exception as e:
        print(f"[{engine}] FATAL adapter init failed: {e}", flush=True)
        meta_fh.close(); fail_fh.close()
        return

    rng = random.Random(hash(engine) & 0xFFFF)

    # Expand cells into the exact list of clips still to make (deficit only).
    tasks = []
    for c in cells:
        have = existing_count(clips_dir, c)
        need = max(0, c.target - have)
        for _ in range(need):
            tasks.append(c)
    rng.shuffle(tasks)
    total = len(tasks)
    if total == 0:
        tqdm.write(f"[{engine:<10}] already complete — nothing to generate.")
        meta_fh.close(); fail_fh.close(); return

    sem = threading.Semaphore(concurrency)

    def pick_text(c: Cell) -> str:
        if c.label == "positive":
            return pos_text
        phrases = cat_phrases.get(c.category) or [pos_text]
        return rng.choice(phrases)

    def make_one(c: Cell):
        text = pick_text(c)
        speed = c.speed_value if c.speed_value != "natural" else 1.0
        fname = cell_prefix(c) + uuid.uuid4().hex + ".wav"
        fpath = clips_dir / c.split / fname
        attempt = 0
        with sem:
            while True:
                attempt += 1
                try:
                    if rate_limiter is not None:   # gate every request (incl. retries)
                        rate_limiter.acquire()
                    samples, sr = adapter.generate(text, c.voice, speed)
                    dur = save_wav_16k(samples, sr, str(fpath))
                    row = {
                        "filename": fname, "engine": c.engine, "split": c.split,
                        "label": c.label, "voice_id": c.voice, "gender": c.gender,
                        "accent": c.accent, "speed_name": c.speed_name,
                        "speed_value": c.speed_value, "text": text, "category": c.category,
                        "sample_rate": TARGET_SR, "channels": 1, "bit_depth": 16,
                        "duration_s": round(dur, 3), "attempts": attempt, "status": "ok",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                    with meta_lock:
                        meta_w.writerow(row); meta_fh.flush()
                    return True
                except Exception as e:
                    if attempt >= max_attempts:
                        with fail_lock:
                            fail_w.writerow({
                                "engine": c.engine, "split": c.split, "label": c.label,
                                "voice": c.voice, "speed_name": c.speed_name,
                                "category": c.category, "text": text, "error": repr(e)[:300],
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            }); fail_fh.flush()
                        return False
                    # exponential backoff (covers rate-limit 429s, timeouts, blips)
                    time.sleep(min(backoff_max, backoff_base * (2 ** (attempt - 1))) + rng.random())

    fails = 0
    with ThreadPoolExecutor(max_workers=concurrency) as ex, \
         tqdm(total=total, desc=f"{engine:<10}", position=position, leave=True,
              unit="clip", dynamic_ncols=True) as pbar:
        futs = [ex.submit(make_one, c) for c in tasks]
        for f in as_completed(futs):
            if f.result() is False:          # parked failure
                fails += 1
                pbar.set_postfix(failed=fails)
            pbar.update(1)

    meta_fh.close(); fail_fh.close()


# ----------------------------------------------------------------------------
# 6. Orchestrator
# ----------------------------------------------------------------------------
def merge_metadata(paths, engines):
    meta_dir = Path(paths["metadata_dir"])
    out = Path(paths["output_dir"]) / "metadata.csv"
    rows, header_written = 0, False
    with open(out, "w", newline="", encoding="utf-8") as ofh:
        w = csv.DictWriter(ofh, fieldnames=METADATA_FIELDS)
        w.writeheader()
        for eng in engines:
            p = meta_dir / f"metadata_{eng}.csv"
            if not p.exists():
                continue
            with open(p, newline="", encoding="utf-8") as ifh:
                for r in csv.DictReader(ifh):
                    w.writerow(r); rows += 1
    print(f"[merge] wrote {rows} rows -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Generate TTS clips for the Hey-Tara dataset.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--engines", default="", help="comma list subset (default: all in config)")
    ap.add_argument("--dry-run", action="store_true", help="print the job plan, generate nothing")
    ap.add_argument("--merge-only", action="store_true", help="only merge metadata_*.csv")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config, encoding="utf-8"))
    paths = {
        "output_dir": config["output_dir"],
        "metadata_dir": str(Path(config["output_dir"]) / "metadata"),
        "failed_dir": str(Path(config["output_dir"]) / "failed"),
    }
    for d in (paths["output_dir"], paths["metadata_dir"], paths["failed_dir"]):
        Path(d).mkdir(parents=True, exist_ok=True)

    all_engines = list(config["target_counts"].keys())
    engines = [e.strip() for e in args.engines.split(",") if e.strip()] or all_engines

    if args.merge_only:
        merge_metadata(paths, engines)
        return

    alloc = load_allocation(config["voice_allocation"])
    neg_yaml = yaml.safe_load(open(config["negative_phrases"], encoding="utf-8"))
    categories = neg_yaml["categories"]

    # Build job plan per engine
    plan = {e: build_cells_for_engine(e, config, alloc, categories) for e in engines}

    print("\n=== JOB PLAN ===")
    grand = 0
    for e in engines:
        tot = sum(c.target for c in plan[e])
        grand += tot
        print(f"  {e:12} cells={len(plan[e]):5}  target clips={tot}")
    print(f"  {'TOTAL':12} target clips={grand}\n")

    if args.dry_run:
        print("dry-run: nothing generated.")
        return

    # Single-instance guard: refuse to start if another generation run is alive.
    # Two concurrent runs each compute the same per-cell deficit and BOTH generate
    # it, producing duplicate/excess clips. flock is held by this process AND its
    # forked children, so the lock stays taken until every worker has exited — even
    # if the parent was Ctrl+C'd but orphaned children are still writing.
    lock_path = Path(paths["output_dir"]) / ".generate.lock"
    lock_fh = open(lock_path, "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ERROR: another generate_data.py run is already active "
              f"(lock held: {lock_path}).\n"
              f"       Wait for it to finish, or kill it, before starting again.",
              flush=True)
        return
    lock_fh.write(f"pid={os.getpid()}\n")
    lock_fh.flush()

    # One isolated process per engine -> true parallelism + fault isolation.
    lock = RLock()                       # shared so the per-engine bars don't garble
    procs = []
    for i, e in enumerate(engines):
        p = Process(target=run_engine,
                    args=(e, config, plan[e], categories, paths, i, lock), name=e)
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    print("\n" * len(engines), flush=True)   # drop below the stacked bars
    for p in procs:
        print(f"[orchestrator] {p.name} exited code={p.exitcode}", flush=True)

    merge_metadata(paths, engines)
    print("ALL DONE. Re-run the same command to fill any remaining deficits (resumable).")


if __name__ == "__main__":
    main()
