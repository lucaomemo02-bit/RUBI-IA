"""Exporta o checkpoint treinado para claudio.bin (formato lido pelo motor C++ do APK).

Formato (little-endian):
  magic  "CLDO" (4 bytes)
  6 x int32: versao(=1), vocab, block, n_layer, n_head, n_embd
  depois, tudo em float32, nesta ordem:
    wte [vocab, E]      (tambem usado como saida)
    wpe [block, E]
    para cada camada:
      ln1.w[E] ln1.b[E]
      qkv.w[3E,E] qkv.b[3E]
      proj.w[E,E] proj.b[E]
      ln2.w[E] ln2.b[E]
      fc.w[4E,E] fc.b[4E]
      fc2.w[E,4E] fc2.b[E]
    lnf.w[E] lnf.b[E]
  Ativacao: GELU aproximada (tanh). LayerNorm eps = 1e-5.
"""
import struct
import sys
import torch


def export(ckpt_path="out/claudio.pt", out_path="out/claudio.bin"):
    ck = torch.load(ckpt_path, map_location="cpu")
    c = ck["config"]
    sd = ck["model"]

    def w(f, t):
        f.write(t.detach().float().contiguous().numpy().tobytes())

    with open(out_path, "wb") as f:
        f.write(b"CLDO")
        f.write(struct.pack("<6i", 1, c["vocab_size"], c["block_size"],
                            c["n_layer"], c["n_head"], c["n_embd"]))
        w(f, sd["wte.weight"])
        w(f, sd["wpe.weight"])
        for i in range(c["n_layer"]):
            p = f"blocks.{i}."
            for name in ["ln1.weight", "ln1.bias", "qkv.weight", "qkv.bias",
                         "proj.weight", "proj.bias", "ln2.weight", "ln2.bias",
                         "fc.weight", "fc.bias", "fc2.weight", "fc2.bias"]:
                w(f, sd[p + name])
        w(f, sd["lnf.weight"])
        w(f, sd["lnf.bias"])
    print(f"Exportado: {out_path}")


if __name__ == "__main__":
    export(*(sys.argv[1:3]))
