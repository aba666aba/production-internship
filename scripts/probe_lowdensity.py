"""诊断低字符密度 PDF：是扫描件、还是图表页为主？"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import pymupdf

RAW = Path("data/raw")
SUSPECTS = [
    "14.卷积神经网络.pdf",
    "chap2-机器学习概述.pdf",
    "chap3-线性模型.pdf",
    "chap6-循环神经网络-MIT.pdf",
]
# 对照组
CONTROLS = ["chap5-卷积神经网络.pdf", "chap1-绪论.pdf"]

print("=" * 96)
print("诊断：低字符密度文件 vs 对照组")
print("=" * 96)
print(f"\n{'文件':<34}{'页':>4}{'字符/页':>9}{'图片/页':>9}{'平均图尺寸':>12}{'判定':>16}")
print("-" * 96)

for name in SUSPECTS + CONTROLS:
    path = RAW / name
    if not path.exists():
        print(f"  {name} 不存在")
        continue
    with pymupdf.open(str(path)) as doc:
        pages = doc.page_count
        total_text = 0
        total_images = 0
        image_areas = []
        for page in doc:
            total_text += len(page.get_text())
            images = page.get_images(full=True)
            total_images += len(images)
            for img in images:
                try:
                    xref = img[0]
                    info = doc.extract_image(xref)
                    image_areas.append((info.get("width", 0), info.get("height", 0)))
                except Exception:
                    pass

    chars_per_page = total_text / max(pages, 1)
    imgs_per_page = total_images / max(pages, 1)
    avg_size = ""
    if image_areas:
        avg_w = sum(a[0] for a in image_areas) / len(image_areas)
        avg_h = sum(a[1] for a in image_areas) / len(image_areas)
        avg_size = f"{avg_w:.0f}x{avg_h:.0f}"

    # 判定逻辑
    if chars_per_page < 100 and imgs_per_page >= 0.8:
        verdict = "图片型 → 需 OCR"
    elif chars_per_page < 100 and imgs_per_page < 0.8:
        verdict = "幻灯片/图表为主"
    else:
        verdict = "正常文本"

    display = name if len(name) <= 32 else name[:29] + "..."
    print(f"{display:<34}{pages:>4}{chars_per_page:>9.0f}{imgs_per_page:>9.1f}"
          f"{avg_size:>12}{verdict:>16}")

print("\n" + "=" * 96)
print("逐页抽样：14.卷积神经网络.pdf 前 5 页与中间 5 页")
print("=" * 96)
path = RAW / "14.卷积神经网络.pdf"
with pymupdf.open(str(path)) as doc:
    indices = list(range(5)) + list(range(doc.page_count // 2, doc.page_count // 2 + 5))
    print(f"\n{'页号':>5}{'字符':>8}{'图片数':>8}  文本样本")
    print("-" * 88)
    for i in indices:
        if i >= doc.page_count:
            continue
        page = doc[i]
        text = page.get_text().strip()
        images = page.get_images(full=True)
        sample = text[:44].replace("\n", " ") if text else "（无文本）"
        print(f"{i+1:>5}{len(text):>8}{len(images):>8}  {sample}")

print("\n" + "=" * 96)
print("结论数据")
print("=" * 96)
need_ocr = []
with_imgs = []
for name in SUSPECTS:
    path = RAW / name
    with pymupdf.open(str(path)) as doc:
        pages = doc.page_count
        text = sum(len(p.get_text()) for p in doc)
        imgs = sum(len(p.get_images(full=True)) for p in doc)
    if text / max(pages, 1) < 100 and imgs / max(pages, 1) >= 0.8:
        need_ocr.append((name, pages, text, imgs))
    else:
        with_imgs.append((name, pages, text, imgs))

print(f"\n需要 OCR 的（图片型）: {len(need_ocr)} 个")
for name, pages, text, imgs in need_ocr:
    print(f"   {name}  {pages} 页, {text} 字符, {imgs} 张图")
print(f"\n无需 OCR 的（幻灯片/图表为主但含文本）: {len(with_imgs)} 个")
for name, pages, text, imgs in with_imgs:
    print(f"   {name}  {pages} 页, {text} 字符, {imgs} 张图")
