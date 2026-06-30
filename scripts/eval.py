"""
Evaluate the model on the test set, WITH the matching frontend
(40-mel natural-log). Reports:
  1. per-class recall / false-positive rate at a few thresholds
  2. the level-invariance check (recall at full / quiet / far volume, with the
     deployment peak-normalization that pipeline.py uses)

Usage:
    python eval.py --model ../model/bcresnet_float32.tflite \
                      --labels ../model/labels.json \
                      --data_root ../../hey_tara_dataset
"""
import argparse, glob, json
import numpy as np, torch, torchaudio, soundfile as sf
from ai_edge_litert.interpreter import Interpreter

SR = 16000
TGT = int(SR * 1.4)            # 22400
MEL = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=512, win_length=480, hop_length=160, n_mels=40)


def pad(w):
    return w[:, :TGT] if w.shape[1] >= TGT else torch.nn.functional.pad(w, (0, TGT - w.shape[1]))


def make_scorer(model, ww_idx):
    interp = Interpreter(model_path=model); interp.allocate_tensors()
    ind = interp.get_input_details()[0]; outd = interp.get_output_details()[0]

    def score(a, norm_peak=None):
        a = a.copy()
        if norm_peak is not None:
            p = float(np.abs(a).max())
            if p > 1e-4:
                a = a / p * norm_peak
        x = (MEL(pad(torch.from_numpy(a).unsqueeze(0))) + 1e-6).log().unsqueeze(0).numpy().astype(np.float32)
        interp.set_tensor(ind["index"], x); interp.invoke()
        o = interp.get_tensor(outd["index"])[0]
        e = np.exp(o - o.max())
        return (e / e.sum())[ww_idx]
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../model/bcresnet_float32.tflite")
    ap.add_argument("--labels", default="../model/labels.json")
    ap.add_argument("--data_root", default="../../hey_tara_dataset")
    ap.add_argument("--norm_peak", type=float, default=0.8)
    args = ap.parse_args()

    labels = json.load(open(args.labels)); ww = labels["hey_tara"]
    score = make_scorer(args.model, ww)
    base = f"{args.data_root}/testing"

    print("\n=== Per-class recall / FP (peak-normalized to %.2f, as deployed) ===" % args.norm_peak)
    for thr in (0.5, 0.7, 0.85):
        print(f"\n threshold {thr}")
        for cls in ("hey_tara", "noise", "unknown"):
            fs = sorted(glob.glob(f"{base}/{cls}/*.wav"))
            fired = sum(score(sf.read(f, dtype="float32")[0], args.norm_peak) > thr for f in fs)
            tag = "RECALL" if cls == "hey_tara" else "FP    "
            print(f"   {cls:<9} {tag}: {100*fired/len(fs):5.1f}%  ({fired}/{len(fs)})")

    print("\n=== Level-invariance: hey_tara recall@0.5 at different mic volumes ===")
    pos = sorted(glob.glob(f"{base}/hey_tara/*.wav"))[:600]
    for scale, name in ((1.0, "full"), (0.3, "x0.3 quiet"), (0.1, "x0.1 very quiet"), (0.05, "x0.05 far")):
        fired = sum(score(sf.read(f, dtype="float32")[0] * scale, args.norm_peak) > 0.5 for f in pos)
        print(f"   {name:<16} {100*fired/len(pos):5.1f}%")


if __name__ == "__main__":
    main()
