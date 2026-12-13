"""Generate high-resolution PNG and multi-size Windows .ico icon in Emerald Forest palette."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def build_icon(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark forest badge (#15221A with #294536 border)
    pad = 24
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=104,
        fill=(21, 34, 26, 255),
        outline=(41, 69, 54, 255),
        width=12,
    )

    # Handle
    draw.line([(316, 316), (408, 408)], fill=(34, 197, 94, 255), width=40)
    draw.ellipse([388, 388, 428, 428], fill=(34, 197, 94, 255))

    # Lens circle
    cx, cy, r = 228, 228, 126
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(13, 20, 16, 255), outline=(34, 197, 94, 255), width=24)

    # Vector lattice polygon
    pts = [(168, 236), (228, 164), (288, 212), (232, 288)]
    draw.polygon(pts, fill=(21, 128, 61, 140), outline=(74, 222, 128, 255))
    draw.line([pts[1], pts[3]], fill=(74, 222, 128, 210), width=6)
    draw.line([pts[0], pts[2]], fill=(74, 222, 128, 210), width=6)
    for idx, (px, py) in enumerate(pts):
        rad = 14
        fill = (240, 253, 244, 255) if idx == 1 else (74, 222, 128, 255)
        draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=fill, outline=(13, 20, 16, 255), width=3)

    png_path = out_dir / "icon.png"
    ico_path = out_dir / "icon.ico"
    img.save(png_path, format="PNG")
    img.save(
        ico_path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    print(f"Generated {png_path} and {ico_path}")


if __name__ == "__main__":
    build_icon(Path(__file__).resolve().parent.parent / "assets")
