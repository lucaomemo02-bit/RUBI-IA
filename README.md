# CLAUDIO

IA feita do zero (modelo GPT pequeno, byte-level, sem API de terceiros).
Logo: `assets/logo.png`.

## Treinar
O treino roda no GitHub Actions (aba Actions) sempre que `train/` ou `data/` mudam,
ou manualmente em "Run workflow". Baixe `claudio-modelo` em Artifacts:
`claudio.pt` (checkpoint) e `claudio.bin` (para o APK).

## Seus textos
Coloque arquivos `.txt` em `data/`. Formato:
```
Usuário: pergunta
CLAUDIO: resposta

```

## Conversar no terminal
`python train/chat.py`

## Formato do claudio.bin
Documentado no topo de `train/export.py`.
