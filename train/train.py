"""Treina o CLAUDIO do zero.  Uso:  python train/train.py --steps 3000"""
import argparse, glob, math, os, time
import numpy as np
import torch
from model import Claudio, ClaudioConfig
from export import export

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--n_layer", type=int, default=4)
ap.add_argument("--n_head", type=int, default=4)
ap.add_argument("--n_embd", type=int, default=256)
ap.add_argument("--block", type=int, default=256)
ap.add_argument("--resume", action="store_true", help="continua de out/claudio.pt")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)

files = sorted(glob.glob(os.path.join(a.data, "*.txt")))
if not files:
    raise SystemExit(f"Nenhum .txt em {a.data}/")
raw = b"".join(open(f, "rb").read() + b"\n\n" for f in files)
data = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
print(f"{len(files)} arquivo(s), {len(data):,} bytes, dispositivo: {dev}")
if len(data) < a.block * 2:
    raise SystemExit("Texto muito curto. Coloque mais texto em data/ (ou use --block menor).")

split = int(len(data) * 0.9)
train, val = data[:split], data[split:]
if len(val) < a.block + 2:
    val = train
train, val = torch.from_numpy(train), torch.from_numpy(val)


def batch(src):
    ix = torch.randint(len(src) - a.block - 1, (a.batch,))
    x = torch.stack([src[i:i + a.block] for i in ix])
    y = torch.stack([src[i + 1:i + a.block + 1] for i in ix])
    return x.to(dev), y.to(dev)


ckpt = os.path.join(a.out, "claudio.pt")
if a.resume and os.path.exists(ckpt):
    ck = torch.load(ckpt, map_location=dev)
    cfg = ClaudioConfig(**ck["config"])
    model = Claudio(cfg).to(dev)
    model.load_state_dict(ck["model"])
    print("Continuando treino salvo.")
else:
    cfg = ClaudioConfig(block_size=a.block, n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd)
    model = Claudio(cfg).to(dev)
print(f"Parametros: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))


def lr_at(s):
    warm = min(100, a.steps // 10 + 1)
    if s < warm:
        return a.lr * (s + 1) / warm
    p = (s - warm) / max(1, a.steps - warm)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate():
    model.eval()
    out = {}
    for n, s in (("treino", train), ("val", val)):
        out[n] = sum(model(*batch(s))[1].item() for _ in range(10)) / 10
    model.train()
    return out


def save():
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, ckpt)


t0 = time.time()
for step in range(a.steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    _, loss = model(*batch(train))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 100 == 0 or step == a.steps - 1:
        e = evaluate()
        print(f"passo {step:5d} | treino {e['treino']:.3f} | val {e['val']:.3f} | {time.time()-t0:.0f}s")
    if step % 500 == 0 and step > 0:
        save()

save()
export(ckpt, os.path.join(a.out, "claudio.bin"))
model.eval()
prompt = "Usuário: Oi, quem é você?\nCLAUDIO:".encode()
x = torch.tensor([list(prompt)], device=dev)
y = model.generate(x, max_new=150, stop=b"\n\n")
print("\n--- amostra ---\n" + bytes(y[0].tolist()).decode("utf-8", errors="replace"))
