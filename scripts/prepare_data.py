import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "belebele" / "Belebele"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def load(lang):
    return [json.loads(line) for line in open(SRC / f"{lang}.jsonl", encoding="utf-8")]


def main():
    bn = load("ben_Beng")
    en = load("eng_Latn")
    en_key = {(r["link"], r["question_number"]): r for r in en}
    bn_by_link = {}
    for r in bn:
        bn_by_link.setdefault(r["link"], []).append(r)
    en_by_link = {}
    for r in en:
        en_by_link.setdefault(r["link"], r)
    links = sorted(en_by_link)
    random.Random(42).shuffle(links)
    test_links = links[:100]
    val_links = links[100:200]
    train_links = links[200:]

    def make(rows, links_subset):
        out = []
        for link in links_subset:
            # pick the first available question for this passage
            r = bn_by_link[link][0]
            e = en_by_link[link]
            out.append(
                {
                    "id": f"{link}#{r['question_number']}",
                    "link": link,
                    "question": r["question"],
                    "options": [r[f"mc_answer{i}"] for i in range(1, 5)],
                    "answer": int(r["correct_answer_num"]) - 1,
                    "passage_en": e["flores_passage"],
                    "passage_bn": r["flores_passage"],
                }
            )
        return out

    splits = {
        "train": make(bn, train_links),
        "val": make(bn, val_links),
        "test": make(bn, test_links),
    }
    kb_en = {link: en_by_link[link]["flores_passage"] for link in links}
    kb_bn = {link: bn_by_link[link][0]["flores_passage"] for link in links}
    for name, rows in splits.items():
        (OUT / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, len(rows))
    (OUT / "kb_en.json").write_text(json.dumps(kb_en, ensure_ascii=False), encoding="utf-8")
    (OUT / "kb_bn.json").write_text(json.dumps(kb_bn, ensure_ascii=False), encoding="utf-8")
    print("kb", len(kb_en))


if __name__ == "__main__":
    main()
