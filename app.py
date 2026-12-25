# ============================================
# PlateLens 车牌识别系统 - 启动入口：命令行参数、预热与服务启动
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-27
# @File   : app.py
# ============================================

"""PlateLens 启动入口。

用法：
    python app.py                 # http://127.0.0.1:5000
    python app.py --port 8000     # 指定端口
    python app.py --host 0.0.0.0  # 局域网访问
    python app.py --no-preload    # 不预热模型，首次识别时再加载
"""

from __future__ import annotations

import argparse
import os

from platelens import __version__, config
from platelens.web import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PlateLens 车牌识别系统")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=5000, help="监听端口")
    parser.add_argument("--debug", action="store_true", help="开启调试模式")
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="不预热模型，首次识别时再加载（显存紧张时可关闭）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app()

    print("=" * 62)
    print(f"  PlateLens 车牌识别系统  v{__version__}")
    print("  检测: YOLOv8n   识别: CRNN + CTC")
    print(f"  服务地址: http://{args.host}:{args.port}")
    if not config.is_ready():
        print("  [警告] 未找到模型权重，请先运行 scripts/cli.py detect 与 rec")
        print("         或把 yolo_plate.pt / crnn_plate.pt 放入 models/ 目录")
    elif args.no_preload:
        print("  模型权重已就绪，首次识别时加载（约数秒）")
    else:
        print("  模型权重已就绪，后台预热中（数秒后引擎自动就绪）")
        # 调试模式会启动父子两个进程，只在子进程预热，避免重复占用显存
        if not args.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
            app.extensions["engine"].warm()
    print("=" * 62)

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
