"""Conversa com o CLAUDIO no terminal (usa out/claudio.pt)."""
import sys, torch
from model import Claudio, ClaudioConfig

ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else "out/claudio.pt", map_location="cpu")
m = Claudio(ClaudioConfig(**ck["config"]))
m.load_state_dict(ck["model"])
m.eval()
print("CLAUDIO (Ctrl+C para sair)")
hist = ""
while True:
    u = input("\nVocê: ")
    hist += f"Usuário: {u}\nCLAUDIO:"
    ids = list(hist.encode())[-(m.c.block_size - 100):]
    x = torch.tensor([ids])
    y = m.generate(x, max_new=100, stop=b"\n\n")
    resp = bytes(y[0].tolist()[len(ids):]).decode("utf-8", errors="replace").split("\n\n")[0].strip()
    print("CLAUDIO:", resp)
    hist += f" {resp}\n\n"
