import json
import pathlib

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

tok = AutoTokenizer.from_pretrained(ROOT / "models/multilingual-e5-small", local_files_only=True)
model = AutoModel.from_pretrained(ROOT / "models/multilingual-e5-small", local_files_only=True)
model.eval()


def embed(texts, prefix, batch=32):
    out = []
    for i in range(0, len(texts), batch):
        chunk = [prefix + t for t in texts[i : i + batch]]
        inputs = tok(chunk, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            h = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
        v = torch.nn.functional.normalize(v, dim=1)
        out.append(v.cpu().numpy())
        print(i + len(chunk), "/", len(texts), flush=True)
    return np.concatenate(out, 0).astype("float32")


def main():
    kb_en = json.loads((DATA / "kb_en.json").read_text(encoding="utf-8"))
    kb_bn = json.loads((DATA / "kb_bn.json").read_text(encoding="utf-8"))
    keys = list(kb_en)
    np.save(DATA / "e5_kb_en.npy", embed([kb_en[k] for k in keys], "passage: "))
    np.save(DATA / "e5_kb_bn.npy", embed([kb_bn[k] for k in keys], "passage: "))
    (DATA / "kb_keys.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    for split in ("train", "val", "test"):
        rows = json.loads((DATA / f"{split}.json").read_text(encoding="utf-8"))
        np.save(DATA / f"e5_{split}_q.npy", embed([r["question"] for r in rows], "query: "))
        flat = [o for r in rows for o in r["options"]]
        opt = embed(flat, "passage: ").reshape(len(rows), 4, -1)
        np.save(DATA / f"e5_{split}_opts.npy", opt)
        print(split, len(rows), flush=True)


if __name__ == "__main__":
    main()
