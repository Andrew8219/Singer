"""App icon files from one picture (2026-09-28).

Run from the repo root with Singer's venv:
    .venv\\Scripts\\python.exe tools\\make_icon.py path\\to\\picture.webp

The user's picture is a rounded square on a dark backdrop.  This cuts the
square out (the backdrop and the corners become transparent) and writes

    singer/assets/icon_1024.png   the master, used for the window icon
    singer/assets/singer.ico      Windows: 16..256 px, PNG-compressed entries
    singer/assets/singer.icns     macOS: 128..1024 px

Qt reads the picture (webp included), so no extra package is needed; the
ICO and ICNS containers are small enough to write by hand.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPainterPath  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "singer" / "assets"

#: The rounded square inside the user's 1254 px picture (measured: border
#: at x 93..1157, y 88..1148; a corner arc of ~300 px).
SQUARE = (91, 87, 1068)          # left, top, side
CORNER = 0.28                    # corner radius as a fraction of the side
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
ICNS_TYPES = ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024))


def cut_square(img: QImage, square=SQUARE, corner=CORNER, size: int = 1024) -> QImage:
    left, top, side = square
    out = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, size, size), size * corner, size * corner)
    p.setClipPath(clip)
    p.drawImage(QRectF(0, 0, size, size), img, QRectF(left, top, side, side))
    p.end()
    return out


def png_bytes(img: QImage, size: int) -> bytes:
    scaled = img.scaled(size, size, Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation)
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    scaled.save(buf, "PNG")
    buf.close()
    return bytes(data)


def ico_bytes(pngs: list[tuple[int, bytes]]) -> bytes:
    """ICO with PNG-compressed images (Windows Vista and later)."""
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries, blobs = b"", b""
    for size, png in pngs:
        dim = 0 if size >= 256 else size          # 0 means 256
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset)
        blobs += png
        offset += len(png)
    return header + entries + blobs


def icns_bytes(pngs: list[tuple[bytes, bytes]]) -> bytes:
    """ICNS with PNG entries (macOS 10.7 and later)."""
    body = b"".join(kind + struct.pack(">I", 8 + len(png)) + png for kind, png in pngs)
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("picture", type=Path)
    args = ap.parse_args(argv)
    _app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    img = QImage(str(args.picture))
    if img.isNull():
        print(f"Не читается картинка: {args.picture}")
        return 1
    master = cut_square(img)
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "icon_1024.png").write_bytes(png_bytes(master, 1024))
    (ASSETS / "singer.ico").write_bytes(ico_bytes([(s, png_bytes(master, s)) for s in ICO_SIZES]))
    (ASSETS / "singer.icns").write_bytes(icns_bytes([(k, png_bytes(master, s)) for k, s in ICNS_TYPES]))
    print(f"Готово: {ASSETS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
