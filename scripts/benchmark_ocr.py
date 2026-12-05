"""Measure OCR on a generated receipt fixture; this is not a general accuracy claim."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datanex.ocr import recognize_document


def main() -> None:
    expected = [
        "Sales Receipt", "Receipt: RCP-4821", "Date: 2026-12-04",
        "Store: Central Market", "Quantity: 2", "Unit price: 15.00",
        "Subtotal: 30.00", "Tax: 2.40", "Total: 32.40",
    ]
    image = Image.new("RGB", (1500, 900), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 56)
    except OSError:
        font = ImageFont.load_default(size=44)
    for index, line in enumerate(expected):
        draw.text((90, 70 + index * 82), line, font=font, fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    started = time.perf_counter()
    result = recognize_document("synthetic_receipt.png", buffer.getvalue())
    text = result["text"].casefold()
    exact = sum(line.casefold() in text for line in expected)
    print(json.dumps({
        "fixture": "generated 9-line 1500x900 receipt",
        "exact_lines": exact,
        "expected_lines": len(expected),
        "fixture_line_match_rate": round(exact / len(expected), 3),
        "end_to_end_seconds": round(time.perf_counter() - started, 3),
        "engine_seconds": result["elapsed_seconds"],
        "pages": result["pages"],
        "limitation": "Synthetic clean text only; not representative of real scans, handwriting, skew, or varied layouts.",
    }, indent=2))


if __name__ == "__main__":
    main()
