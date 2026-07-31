"""OCR 后端服务 — 加载模型 → 接收上传 → 跑流水线 → SSE 流式返回"""
import sys
import os
import tempfile
import traceback
import json
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
import asyncio

# ---- 导入流水线函数 ----
sys.path.insert(0, str(Path(__file__).parent))
from ocr_pipeline import (
    detect_type, convert_to_images, preprocess,
    ocr_page, judge_preprocess,
)

app = FastAPI(title="OCR 工具箱")

# ---- 启动时加载模型 ----
print("⏳ 正在加载 OCR 模型（Qwen2-VL-7B）...")
from mlx_vlm import load
from mlx_vlm.utils import load_config

MODEL, PROCESSOR = load("mlx-community/Qwen2-VL-7B-Instruct-4bit")
CONFIG = load_config("mlx-community/Qwen2-VL-7B-Instruct-4bit")
print("✅ 模型就绪，可以接收请求\n")


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent / "index.html"
    return html_path.read_text(encoding="utf-8")


def sse(data: dict) -> str:
    """格式化为 SSE 事件"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/ocr")
async def api_ocr(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Query("auto"),
):
    """SSE 流式 OCR：实时推送每页进度，最终返回完整结果"""

    async def event_stream():
        # ---- 1. 保存临时文件 ----
        suffix = Path(file.filename).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        try:
            # ---- 2. 类型检测 ----
            ft = detect_type(tmp_path)
            if ft is None:
                yield sse({"error": f"不支持的格式: {suffix}"})
                return

            # ---- 3. 格式转换 ----
            yield sse({"status": "converting", "message": "正在转换格式..."})
            images = convert_to_images(tmp_path)
            total = len(images)
            yield sse({"status": "ready", "pages": total, "message": f"共 {total} 页，开始识别"})

            # ---- 4. 逐页识别 ----
            all_text = []
            for i, img in enumerate(images, start=1):
                yield sse({"status": "ocr", "page": i, "total": total,
                           "message": f"正在识别第 {i}/{total} 页..."})

                # 预处理决策
                if mode == "raw":
                    pass
                elif mode == "auto":
                    if judge_preprocess(MODEL, PROCESSOR, CONFIG, img):
                        img = preprocess(img)
                else:
                    img = preprocess(img)

                # 跑 OCR（同步调用，在 async 中会阻塞，但这不是高并发服务无所谓）
                loop = asyncio.get_event_loop()
                text = await loop.run_in_executor(
                    None, ocr_page, MODEL, PROCESSOR, CONFIG, img, i, 8192
                )
                all_text.append(f"## 第 {i} 页\n\n{text}")

                yield sse({"status": "page_done", "page": i, "total": total,
                           "message": f"第 {i}/{total} 页完成"})

            # ---- 5. 合并输出 ----
            merged = "\n\n---\n\n".join(all_text)

            yield sse({
                "status": "complete",
                "filename": file.filename,
                "pages": total,
                "markdown": merged,
            })

        except Exception as e:
            traceback.print_exc()
            yield sse({"error": str(e)})

        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",   # 禁用 Nginx 缓冲
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8899)
