"""
Trainer — faithful to the original Qualcomm / StuartIanNaylor bcresnet
recipe ("what the repo implemented"), adapted only where our task requires:

  Faithful to reference:
    * Architecture: bcresnet_qc.BCResNets(int(tau*8))  (dilation + transitions + SSN)
    * Frontend: LogMel = (MelSpectrogram(n_fft=512, win=480, hop=160, n_mels=40)+1e-6).log()
    * SpecAugment on train features (freq_para per tau {1.5:1,2:3,3:5,...}, time=20, 2 masks)
    * Optimizer: SGD(lr=0, weight_decay=1e-3, momentum=0.9)
    * Schedule: per-iteration linear warmup (5 ep) -> cosine decay to 0, init_lr=5e-4
    * Loss: plain CrossEntropy (no label smoothing); batch 100; 300 epochs
    * Online noise augmentation OFF (reference trains augment=False; our dataset is
      already offline-augmented the way Roly's add_noise.py does it)

  Necessary deviations for "hey tara":
    * 3 classes (hey_tara/noise/unknown) via our CustomAudioDataset folder scan
    * 1.4 s clips (22400) instead of GSC's 1.0 s  (phrase is longer than one word)

Saves best_qc.pth (best val acc) + last_qc.pth (resume) and exports float32/int8 .tflite.
"""
import os, json, argparse, gc, traceback
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from bcresnet_qc import BCResNets
from utils import CustomAudioDataset, Padding

SR = 16000
# reference SpecAugment frequency-mask param per tau
FREQ_PARA = {1: 0, 1.5: 1, 2: 3, 3: 5, 6: 7, 8: 7}


class LogMel(nn.Module):
    """(MelSpectrogram + 1e-6).log() — reference frontend."""
    def __init__(self, device, n_mels=40, n_fft=512, win=480, hop=160):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR, n_fft=n_fft, win_length=win, hop_length=hop, n_mels=n_mels
        ).to(device)

    def forward(self, x):
        return (self.mel(x) + 1e-6).log()


def spec_augment(x, freq_para, time_para=20, n_freq=2, n_time=2):
    """Reference spec_augment, in-place on a single feature [1, F, T]."""
    lenF, lenT = x.shape[1:3]
    for _ in range(n_freq):
        f = int(np.random.uniform(0.0, freq_para))
        if f > 0 and lenF - f > 0:
            f0 = np.random.randint(0, lenF - f)
            x[:, f0:f0 + f, :] = 0
    for _ in range(n_time):
        t = int(np.random.uniform(0.0, time_para))
        if t > 0 and lenT - t > 0:
            t0 = np.random.randint(0, lenT - t)
            x[:, :, t0:t0 + t] = 0
    return x


def evaluate(model, loader, feat, device):
    model.eval()
    correct = 0; total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device); labels = labels.to(device)
            x = feat(inputs)
            out = model(x)
            pred = torch.argmax(out, dim=-1)
            correct += (pred == labels).sum().item(); total += labels.numel()
    return 100.0 * correct / max(1, total)


def export_models(model, n_mels, spec_width, out_dir):
    cpu = torch.device("cpu"); model.to(cpu).eval()
    dummy = (torch.randn(1, 1, n_mels, spec_width),)
    f32 = os.path.join(out_dir, "bcresnet_float32.tflite")
    try:
        import litert_torch
        print("Exporting Float32 LiteRT...")
        litert_torch.convert(model, dummy).export(f32)
        print(f"[ok] {f32}")
    except ImportError:
        print("[warn] litert_torch not installed; skipping float32 export.")
    except Exception as e:
        print(f"[err] float32 export failed: {e}")
    try:
        from ai_edge_quantizer import quantizer as aeq, recipe
        i8 = os.path.join(out_dir, "bcresnet_int8.tflite")
        print("Exporting INT8 LiteRT...")
        qt = aeq.Quantizer(f32)
        qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        qt.quantize().export_model(i8, overwrite=True)
        print(f"[ok] {i8}")
    except ImportError:
        print("[warn] ai-edge-quantizer not installed; skipping int8 export.")
    except Exception:
        traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="hey_tara_dataset")
    ap.add_argument("--out", default="runs/round")
    ap.add_argument("--tau", type=float, default=2.0, choices=[1, 1.5, 2, 3, 6, 8])
    ap.add_argument("--n_mels", type=int, default=40)
    ap.add_argument("--clip_duration", type=float, default=1.4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--init_lr", type=float, default=5e-4)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export_only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_len = int(SR * args.clip_duration)
    print(f"device={device}  tau={args.tau}  n_mels={args.n_mels}  clip={args.clip_duration}s  "
          f"target_len={target_len}  epochs={args.epochs}")

    tfm = transforms.Compose([Padding(target_len=target_len)])
    train_ds = CustomAudioDataset(args.data_root, subset="training", transform=tfm)
    valid_ds = CustomAudioDataset(args.data_root, subset="validation", transform=tfm)
    test_ds  = CustomAudioDataset(args.data_root, subset="testing", transform=tfm)
    classes = train_ds.classes
    num_classes = len(classes)
    print(f"classes={classes} ({num_classes})")
    # persist labels.json (alphabetical: hey_tara=0, noise=1, unknown=2)
    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump(train_ds.class_to_idx, f, indent=4)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=False, pin_memory=pin,
                              persistent_workers=args.workers > 0)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, num_workers=args.workers,
                              pin_memory=pin, persistent_workers=args.workers > 0)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=pin)

    feat = LogMel(device, n_mels=args.n_mels).to(device)
    spec_width = feat(torch.zeros(1, 1, target_len, device=device)).shape[-1]
    print(f"feature spec shape: [1,1,{args.n_mels},{spec_width}]")

    model = BCResNets(int(args.tau * 8), num_classes=num_classes).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model: BC-ResNet-{args.tau}  params={nparams:,}")

    if args.export_only:
        ck = torch.load(os.path.join(args.out, "best_qc.pth"), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); print(f"loaded best_qc.pth (val_acc {ck.get('best_acc')})")
        export_models(model, args.n_mels, spec_width, args.out)
        return

    optimizer = torch.optim.SGD(model.parameters(), lr=0, weight_decay=1e-3, momentum=0.9)
    n_warmup = len(train_loader) * args.warmup_epochs
    total_iter = len(train_loader) * args.epochs
    freq_para = FREQ_PARA[args.tau]
    print(f"specaug freq_para={freq_para} time=20 (2 masks each)")

    start_epoch = 0; iterations = 0; best_acc = -1.0
    last_path = os.path.join(args.out, "last_qc.pth")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1; iterations = ck["iterations"]; best_acc = ck["best_acc"]
        print(f"RESUME from epoch {start_epoch}/{args.epochs} (iters={iterations}, best_acc={best_acc:.3f})")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        loop = tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs}")
        for inputs, labels in loop:
            iterations += 1
            if iterations < n_warmup:
                lr = args.init_lr * iterations / n_warmup
            else:
                lr = 0.5 * args.init_lr * (1 + np.cos(np.pi * (iterations - n_warmup) / (total_iter - n_warmup)))
            for g in optimizer.param_groups:
                g["lr"] = lr

            inputs = inputs.to(device, non_blocking=pin); labels = labels.to(device, non_blocking=pin)
            x = feat(inputs)
            for i in range(x.shape[0]):
                spec_augment(x[i], freq_para)
            out = model(x)
            loss = F.cross_entropy(out, labels)
            loss.backward()
            optimizer.step()
            model.zero_grad()
            loop.set_postfix(loss=f"{loss.item():.3f}", lr=f"{lr:.2e}")

        val_acc = evaluate(model, valid_loader, feat, device)
        print(f"epoch {epoch+1}: val_acc={val_acc:.3f}  lr={lr:.6f}")

        ck = {"epoch": epoch, "iterations": iterations, "model": model.state_dict(),
              "optimizer": optimizer.state_dict(), "best_acc": best_acc, "classes": classes}
        torch.save(ck, last_path)
        if val_acc > best_acc:
            best_acc = val_acc
            ck["best_acc"] = best_acc
            torch.save(ck, os.path.join(args.out, "best_qc.pth"))
            print(f"  -> new best {best_acc:.3f} saved")

    # final test on best
    bestck = torch.load(os.path.join(args.out, "best_qc.pth"), map_location=device, weights_only=False)
    model.load_state_dict(bestck["model"])
    test_acc = evaluate(model, test_loader, feat, device)
    print(f"\nTEST acc (best, val={best_acc:.3f}): {test_acc:.3f}")
    export_models(model, args.n_mels, spec_width, args.out)
    print("DONE")


if __name__ == "__main__":
    main()
