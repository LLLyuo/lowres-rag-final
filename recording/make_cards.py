# -*- coding: utf-8 -*-
"""Generate intro/outro title cards for the <=1-minute demo video."""
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "final_lowres_rag", "recording", "frames")
os.makedirs(OUT, exist_ok=True)
W, H = 1260, 701
FONT_CN = r"C:\Windows\Fonts\msyh.ttc"
FONT_CN_B = r"C:\Windows\Fonts\msyhbd.ttc"


def gradient(bg1=(10, 26, 58), bg2=(16, 63, 104)):
    img = Image.new("RGB", (W, H), bg1)
    px = img.load()
    for y in range(H):
        for x in range(W):
            t = (x / W + y / H) / 2.0
            px[x, y] = (int(bg1[0] * (1 - t) + bg2[0] * t),
                        int(bg1[1] * (1 - t) + bg2[1] * t),
                        int(bg1[2] * (1 - t) + bg2[2] * t))
    return img


def center(draw, y, text, font, fill=(255, 255, 255)):
    box = draw.textbbox((0, 0), text, font=font)
    w = box[2] - box[0]
    draw.text(((W - w) / 2, y), text, font=font, fill=fill)


def intro():
    img = gradient()
    d = ImageDraw.Draw(img)
    f_small = ImageFont.truetype(FONT_CN, 26)
    f_title = ImageFont.truetype(FONT_CN_B, 50)
    f_sub = ImageFont.truetype(FONT_CN, 28)
    f_info = ImageFont.truetype(FONT_CN, 25)
    f_note = ImageFont.truetype(FONT_CN, 20)
    d.rectangle([110, 135, 170, 143], fill=(91, 200, 255))
    center(d, 78, "《人工智能》期末课程论文 · 项目运行 DEMO", f_small, (160, 220, 255))
    center(d, 200, "面向低资源语言的检索增强推理", f_title)
    center(d, 285, "小样本特征校准 · A*/MCTS 证据路径搜索 · 事实一致性门控", f_sub, (190, 230, 255))
    d.line([(310, 365), (950, 365)], fill=(91, 200, 255), width=2)
    center(d, 405, "罗杨   202522110316   食品学院", f_info)
    center(d, 458, "指导教师：王美华 副教授", f_info, (200, 215, 235))
    center(d, 538, "离线复现模式：E5 嵌入与 DeepSeek 输出为真实调用缓存；检索、校准与路径搜索实时计算", f_note, (170, 190, 210))
    center(d, 578, "Belebele Bengali  ·  488 English evidence passages  ·  A*/MCTS + FS-Cal", f_note, (170, 190, 210))
    img.save(os.path.join(OUT, "_intro.png"))


def outro():
    img = gradient(bg1=(8, 32, 28), bg2=(14, 84, 67))
    d = ImageDraw.Draw(img)
    f_big = ImageFont.truetype(FONT_CN_B, 46)
    f_sub = ImageFont.truetype(FONT_CN, 25)
    f_body = ImageFont.truetype(FONT_CN, 23)
    center(d, 52, "DEMO 完成：关键结果", f_big)
    lines = [
        "E5 原方案：检索 R@1 0.63 / R@3 0.80     →     FS-Cal：R@1 0.90 / R@3 0.94",
        "A* 证据路径搜索：R@1 0.90 / R@3 0.94 / MRR 0.927（平均扩展 20 个节点）",
        "MCTS 证据路径：R@1 0.90 / R@3 0.94 / MRR 0.927",
        "原 E5 Top-3 漏检的 20 题中，新证据路径恢复 16 题",
        "同模型端到端重跑：B2 旧 E5 准确率 0.80 → FS-Cal+A* 新证据 0.90（B3-Full 0.91）",
        "新证据 B3-S：覆盖率 0.73，已答准确率 0.973、已答证据不支持率 0.027",
        "结论：低资源 RAG 需要“对比检索 × 特征校准 × 证据路径 × 事实门控”的闭环",
    ]
    y = 155
    for i, line in enumerate(lines):
        center(d, y, line, f_body if i < len(lines) - 1 else f_sub,
               (255, 255, 255) if i < len(lines) - 1 else (190, 255, 220))
        y += 62
    center(d, 625, "谢谢观看  ·  罗杨 202522110316", f_sub, (190, 220, 210))
    img.save(os.path.join(OUT, "_outro.png"))


if __name__ == "__main__":
    intro()
    outro()
    print("cards saved to", OUT)
