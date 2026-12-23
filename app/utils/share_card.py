from io import BytesIO
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

WIDTH, HEIGHT = 1080, 1350
BACKGROUND = (250, 246, 238)
INK = (40, 30, 30)
ACCENT = (150, 30, 50)
MUTED = (110, 100, 95)


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _lines(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, max_lines: int) -> list[str]:
    for width in range(60, 10, -2):
        lines = wrap(text, width)
        if all(draw.textlength(line, font=font) <= max_width for line in lines):
            break
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(" .,") + "…"
    return lines


def build_share_card(
    look_image: bytes, style_name: str, category: str, swatches: list[tuple[str, bytes]]
) -> bytes:
    """Compose a 4:5 JPEG card (generated look + fabric swatches) sized for WhatsApp."""
    card = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(card)

    draw.text((40, 30), "APPLE CUT PIECE CENTER", font=_font(26), fill=ACCENT)
    title_font = _font(44)
    y = 70
    for line in _lines(draw, style_name, title_font, WIDTH - 80, 2):
        draw.text((40, y), line, font=title_font, fill=INK)
        y += 52

    look_box = (40, 190, 700, 1180)
    with Image.open(BytesIO(look_image)) as look:
        fitted = ImageOps.contain(look.convert("RGB"), (look_box[2] - look_box[0], look_box[3] - look_box[1]))
    draw.rectangle(look_box, fill=(235, 228, 218))
    card.paste(fitted, (
        look_box[0] + (look_box[2] - look_box[0] - fitted.width) // 2,
        look_box[1] + (look_box[3] - look_box[1] - fitted.height) // 2,
    ))

    label_font = _font(22)
    draw.text((730, 190), "FABRICS USED", font=label_font, fill=MUTED)
    tile, top = 280, 225
    for label, data in swatches[:3]:
        with Image.open(BytesIO(data)) as swatch:
            card.paste(ImageOps.fit(swatch.convert("RGB"), (tile, tile)), (730, top))
        draw.rectangle((730, top, 730 + tile, top + tile), outline=(200, 190, 180), width=2)
        for index, line in enumerate(_lines(draw, label, label_font, tile, 1)):
            draw.text((730, top + tile + 6 + index * 26), line, font=label_font, fill=INK)
        top += tile + 40

    draw.line((40, 1205, WIDTH - 40, 1205), fill=(210, 200, 190), width=2)
    draw.text((40, 1225), category, font=_font(30), fill=ACCENT)
    draw.text((40, 1270), "AI design preview. Visit us to choose your fabrics and get it stitched.",
              font=_font(24), fill=MUTED)

    buffer = BytesIO()
    card.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()
