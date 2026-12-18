"""Recover the project logo from the artwork embedded in Figure 1."""
import base64
import struct
from pathlib import Path
from xml.etree import ElementTree as ET


def load_logo(figure):
    root = ET.parse(figure).getroot()
    for node in root.iter("{http://www.w3.org/2000/svg}image"):
        href = node.get("{http://www.w3.org/1999/xlink}href", "")
        if not href.startswith("data:image/png;base64,"):
            continue
        png = base64.b64decode(href.split(",", 1)[1])
        if png[:8] != b"\x89PNG\r\n\x1a\n":
            continue
        width, height = struct.unpack(">II", png[16:24])
        if width == height and width == 1254:
            return png, width, height
    raise ValueError("The project logo was not found in Figure 1.")


def main():
    folder = Path(__file__).resolve().parent
    png, width, height = load_logo(folder.parent / "artwork" / "Fig1.svg")
    data = base64.b64encode(png).decode("ascii")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}">\n'
        '<title>ReservoirRx</title>\n'
        f'<image width="{width}" height="{height}" xlink:href="data:image/png;base64,{data}"/>\n'
        '</svg>\n'
    )
    # Keep both filenames for clients that use the original logo and mark paths.
    for stem in ("ReservoirRx_logo", "ReservoirRx_mark"):
        (folder / (stem + ".png")).write_bytes(png)
        (folder / (stem + ".svg")).write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
