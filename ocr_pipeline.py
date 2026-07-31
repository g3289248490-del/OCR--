"""
OCR 流水线 — 自动检测 → 转换 → 预处理 → 识别 → 输出
用法：python ocr_pipeline.py 文件路径 [选项]
选项：
  --raw          跳过预处理，保留原图颜色（彩色文档、区块分隔明显的文档推荐）
  --contrast N   对比度倍数，默认 1.5（1.0=不变，2.0=更强）
  --no-sharpen   跳过锐化
  --dpi N        PDF 渲染 DPI，默认 200
"""

import sys
import os
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


# ============================================================
# 第 1 步：类型检测
# ============================================================
def detect_type(filepath):
    ext = Path(filepath).suffix.lower()
    pdf_exts = {'.pdf'}
    img_exts = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif'}
    if ext in pdf_exts:
        return 'pdf'
    elif ext in img_exts:
        return 'image'
    else:
        return None


# ============================================================
# 第 2 步：格式转换（PDF → 多张图片）
# ============================================================
def convert_to_images(filepath, dpi=200):
    file_type = detect_type(filepath)

    if file_type == 'pdf':
        try:
            import fitz
        except ImportError:
            print("❌ 请先安装 PyMuPDF: pip install PyMuPDF")
            sys.exit(1)

        print(f"📄 检测到 PDF，正在逐页转换（{dpi} DPI）...")
        doc = fitz.open(filepath)
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        doc.close()
        print(f"   共 {len(images)} 页")
        return images

    elif file_type == 'image':
        print(f"🖼️  检测到图片: {Path(filepath).name}")
        img = Image.open(filepath).convert("RGB")
        return [img]

    else:
        print(f"❌ 不支持的格式: {Path(filepath).suffix}")
        sys.exit(1)


# ============================================================
# 第 3 步：预处理（可选）
# ============================================================
def preprocess(image, contrast=1.5, sharpen=True):
    """
    转灰度 → 拉对比度 → 锐化
    参数可调，彩色文档建议用 --raw 跳过
    """
    img = image.copy()
    img = img.convert("L")

    if contrast != 1.0:
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast)

    if sharpen:
        img = img.filter(ImageFilter.SHARPEN)

    img = img.convert("RGB")
    return img


# ============================================================
# 第 3.5 步：让模型判断要不要预处理
# ============================================================
def judge_preprocess(model, processor, config, image):
    """
    让模型自己看一眼图片，判断是否需要预处理（灰度+对比度）。
    返回 True = 需要预处理 / False = 原图就能打
    """
    prompt = (
        "只看图片质量，不看内容。回答一个字："
        "如果图片文字模糊、对比度低、底色发灰导致文字看不清，回复「要」。"
        "如果文字清晰、对比度足够、直接能做 OCR，回复「不」。"
    )
    formatted = apply_chat_template(processor, config, prompt, num_images=1)

    output = generate(
        model, processor, formatted, [image],
        max_tokens=8,          # 只要一个字，超快
        temperature=0.0,
    )
    answer = output.text.strip()
    need = "要" in answer and "不" not in answer
    print(f"   🤖 模型判断: {'需要预处理' if need else '原图可用，跳过预处理'}")
    return need


# ============================================================
# 第 4 步：OCR 识别
# ============================================================
def ocr_page(model, processor, config, image, page_num=1, max_tokens=8192):
    prompt = (
        "请仔细识别图片中的所有文字内容，不要遗漏任何区域。"
        "即使文字之间有较大的空白间隔、分隔线、色块背景，也要逐一提取每个区块的文字。"
        "保留原始排版格式（标题层级、表格、列表），输出为 Markdown。"
    )
    formatted = apply_chat_template(processor, config, prompt, num_images=1)

    print(f"   🔍 正在识别第 {page_num} 页...", end="", flush=True)

    output = generate(
        model,
        processor,
        formatted,
        [image],
        max_tokens=max_tokens,
        temperature=0.0,
    )

    print(" 完成")
    return output.text


# ============================================================
# 主流程
# ============================================================
def main():
    # ---- 0. 解析参数 ----
    if len(sys.argv) < 2:
        print("用法: python ocr_pipeline.py 文件路径 [选项]")
        print("选项:")
        print("  --raw          跳过预处理，保留原图颜色（彩色文档推荐）")
        print("  --auto         让模型自动判断是否需要预处理")
        print("  --contrast N    对比度倍数，默认 1.5")
        print("  --no-sharpen   跳过锐化")
        print("  --dpi N         PDF 渲染 DPI，默认 200")
        print("示例: python ocr_pipeline.py 简历.pdf --auto")
        sys.exit(1)

    args = sys.argv[1:]
    filepath = args[0]
    use_raw = "--raw" in args
    use_auto = "--auto" in args
    use_sharpen = "--no-sharpen" not in args
    dpi = 200
    contrast = 1.5

    for i, a in enumerate(args):
        if a == "--contrast" and i + 1 < len(args):
            contrast = float(args[i + 1])
        if a == "--dpi" and i + 1 < len(args):
            dpi = int(args[i + 1])

    if not os.path.exists(filepath):
        print(f"❌ 文件不存在: {filepath}")
        sys.exit(1)

    # ---- 1. 类型检测 ----
    file_type = detect_type(filepath)
    print(f"📋 文件类型: {file_type}")

    # ---- 2. 格式转换 ----
    images = convert_to_images(filepath, dpi=dpi)

    # ---- 3. 加载模型 ----
    print("⏳ 加载模型中...")
    model, processor = load("mlx-community/Qwen2-VL-7B-Instruct-4bit")
    config = load_config("mlx-community/Qwen2-VL-7B-Instruct-4bit")
    print("✅ 模型就绪\n")

    # ---- 4. 逐页识别 ----
    all_text = []
    total = len(images)

    for i, img in enumerate(images, start=1):
        # 4a. 决定是否预处理
        if use_raw:
            print(f"   🎨 跳过预处理，保留原图颜色")
        elif use_auto:
            # 让模型自己判断
            if judge_preprocess(model, processor, config, img):
                img = preprocess(img, contrast=contrast, sharpen=use_sharpen)
        else:
            # 默认：预处理
            img = preprocess(img, contrast=contrast, sharpen=use_sharpen)

        # 4b. OCR
        text = ocr_page(model, processor, config, img, page_num=i)
        all_text.append(f"## 第 {i} 页\n\n{text}")

        print(f"   [{i}/{total}] 第 {i} 页完成")

    # ---- 5. 输出 ----
    out_name = Path(filepath).stem + "_解析.md"
    out_path = Path(__file__).parent / out_name

    merged = "\n\n---\n\n".join(all_text)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(merged)

    print(f"\n✅ 搞定！输出: {out_path}")


if __name__ == "__main__":
    main()
