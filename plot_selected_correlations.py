from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

data = [
    ('DFT feature', 'Consonance', 'Tension', 'Positive valence'),
    ('Re(X₃)', 0.570, -0.606, 0.711),
    ('Im(X₄)', -0.560, 0.428, -0.507),
    ('Re(X₅)', 0.536, -0.529, 0.357),
    ('Im(X₅)', 0.305, -0.510, 0.743),
]

font_dir = Path(r'C:\Windows\Fonts')
def calibri(size, bold=False):
    font = ImageFont.truetype(str(font_dir / ('calibrib.ttf' if bold else 'calibri.ttf')), size)
    assert font.getname() == ('Calibri', 'Bold' if bold else 'Regular')
    return font

width, height = 1860, 1160
img = Image.new('RGB', (width, height), 'white')
draw = ImageDraw.Draw(img)
ink = '#17212C'
muted = '#394653'
colors = ('#235785', '#A94D24', '#1C786E')

title_font = calibri(59, True)
label_font = calibri(48, True)
axis_font = calibri(45)
tick_font = calibri(42)
value_font = calibri(41)
legend_font = calibri(44)

left, right = 303, 1735
top, bottom = 151, 920
def x_at(value):
    return round(left + (value + 1) * (right - left) / 2)

draw.text((width / 2, 73), 'Selected Pearson correlations', font=title_font,
          fill=ink, anchor='mm')
assert draw.textbbox((width / 2, 73), 'Selected Pearson correlations', font=title_font,
                     anchor='mm')[3] < top
for tick in (-1, -0.5, 0, 0.5, 1):
    x = x_at(tick)
    draw.line((x, top, x, bottom), fill='#54616D' if tick == 0 else '#D6DBE0',
              width=4 if tick == 0 else 2)
    formatted = '0' if tick == 0 else f'{tick:.1f}'.replace('-', '−')
    draw.text((x, 963), formatted, font=tick_font, fill=muted, anchor='mm')

x_zero = x_at(0)
for i, (label, *values) in enumerate(data[1:]):
    center_y = 242 + 192 * i
    draw.text((left - 42, center_y), label, font=label_font, fill=ink, anchor='rm')
    for j, (r, color) in enumerate(zip(values, colors)):
        y = center_y + (j - 1) * 46
        x = x_at(r)
        draw.rectangle((min(x_zero, x), y - 15, max(x_zero, x), y + 15), fill=color)
        value = f'{r:+.3f}'.replace('-', '−')
        text_x = x + (13 if r > 0 else -13)
        anchor = 'lm' if r > 0 else 'rm'
        value_box = draw.textbbox((text_x, y), value, font=value_font, anchor=anchor)
        assert left < value_box[0] and value_box[2] < right
        draw.text((text_x, y), value, font=value_font, fill=ink, anchor=anchor)
    if i < len(data) - 2:
        split_y = center_y + 96
        draw.line((left, split_y, right, split_y), fill='#E5E8EB', width=2)

draw.text((width / 2, 1026), 'Pearson correlation coefficient (r)',
          font=axis_font, fill=ink, anchor='mm')
legend_y = 1100
labels = data[0][1:]
marker, inset, gap = 35, 15, 72
widths = [marker + inset + draw.textlength(label, font=legend_font) for label in labels]
x = (width - sum(widths) - gap * (len(labels) - 1)) / 2
for label, color, item_width in zip(labels, colors, widths):
    draw.rectangle((int(x), legend_y - 15, int(x) + marker, legend_y + 15), fill=color)
    draw.text((x + marker + inset, legend_y), label, font=legend_font, fill=ink, anchor='lm')
    x += item_width + gap

chart_file = Path('Figure_9_Pearson_Correlations.png')
img.save(chart_file, dpi=(300, 300), optimize=True)
