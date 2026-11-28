from functools import lru_cache
from math import atan2, cos, hypot, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(r'C:\Windows\Fonts')
INK = '#192936'
SUBTLE = '#475766'
GUIDE = '#B7C3CD'
MAJOR = '#1E5A88'
MINOR = '#884266'
MIRROR = '#687477'

@lru_cache
def font(size, bold=False):
    result = ImageFont.truetype(str(FONT_DIR / ('calibrib.ttf' if bold else 'calibri.ttf')), size)
    assert result.getname()[0] == 'Calibri'
    return result

def text(position, label, size, fill=INK, bold=False, anchor='mm'):
    draw.text(position, label, font=font(size, bold), fill=fill, anchor=anchor)

def arrow(points, color, width=5, tip=19):
    draw.line(points, fill=color, width=width, joint='curve')
    x, y = points[-1]
    x0, y0 = points[-2]
    a = atan2(y-y0, x-x0)
    draw.polygon([(x, y), (x-tip*cos(a-.5), y-tip*sin(a-.5)),
                  (x-tip*cos(a+.5), y-tip*sin(a+.5))], fill=color)

def dashed_line(start, end, color, width=3, dash=11, gap=9):
    dx, dy = end[0]-start[0], end[1]-start[1]
    length = hypot(dx, dy)
    for d in range(0, int(length), dash+gap):
        e = min(d+dash, length)
        draw.line([(start[0]+p*dx/length, start[1]+p*dy/length) for p in (d,e)],
                  fill=color, width=width)

def dot(center, radius, fill, outline=None, width=1):
    x, y = center
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill,
                 outline=outline, width=width)

def save(image, filename):
    image.save(filename, dpi=(300, 300), optimize=True)

TRIADS = {
    'C major': (0, 4, 7),
    'D major': (2, 6, 9),
    'F minor': (0, 5, 8),
    'C minor': (0, 3, 7),
}
PITCH_NAMES = ('C','G','D','A','E','B','F#','Db','Ab','Eb','Bb','F')
image = Image.new('RGB', (1700, 1180), 'white')
draw = ImageDraw.Draw(image)
text((850, 48), 'Transposition and reflection on the circle of fifths', 54, bold=True)

def fifths(name, center, color, show_axis):
    cx, cy = center
    radius = 158
    chosen = {7*n % 12 for n in TRIADS[name]}
    def at(j, radius):
        angle = j * pi / 6 - pi / 2
        return round(cx + radius*cos(angle)), round(cy + radius*sin(angle))
    text((cx, cy-242), name, 50, color, bold=True)
    dot(center, radius, None, GUIDE, 4)
    polygon = [at(j, radius) for j in sorted(chosen)]
    draw.polygon(polygon, fill='#E7F1F8' if color == MAJOR else '#F5E9EF')
    if show_axis:
        dashed_line((cx,cy-radius-10),(cx,cy+radius+10), MIRROR, width=3)
    draw.line(polygon + [polygon[0]], fill=color, width=5, joint='curve')
    for j, label in enumerate(PITCH_NAMES):
        marked = j in chosen
        dot(at(j, radius), 12 if marked else 5, color if marked else '#9EADB8',
            'white' if marked else None, 2)
        text(at(j, radius+40), label, 39, color if marked else SUBTLE, bold=marked)

fifths('C major', (403, 362), MAJOR, True)
fifths('D major', (1297, 362), MAJOR, False)
fifths('F minor', (403, 906), MINOR, True)
fifths('C minor', (1297, 906), MINOR, False)
for y, first, second, color in [
    (362, 'Transpose +2 semitones', '2 steps clockwise', MAJOR),
    (906, 'Transpose +7 semitones', '1 step clockwise', MINOR),
]:
    text((850, y - 64), first, 37, color, True)
    text((850, y - 26), second, 33, SUBTLE)
    arrow([(655, y + 14), (1045, y + 14)], color, width=5, tip=22)
arrow([(403, 590), (403, 633)], MIRROR, width=5, tip=18)
text((453, 608), 'Reflect across the C–F# axis', 37, SUBTLE, True, 'lm')
save(image, 'Circle_of_Fifths_Triads.png')

image = Image.new('RGB', (1700, 1100), 'white')
draw = ImageDraw.Draw(image)
text((850, 53), 'The four triads in the complex plane', 55, bold=True)
text((850, 109), 'The first DFT coefficient X[1]', 41, SUBTLE)

cx, cy, scale = 835, 565, 670
def on_plot(real, imag):
    return round(cx + scale * real), round(cy - scale * imag)
def coefficient(notes):
    return (sum(cos(-2*pi*n/12) for n in notes),
            sum(sin(-2*pi*n/12) for n in notes))
coords = {name: coefficient(notes) for name, notes in TRIADS.items()}
radius = hypot(*coords['C major'])
assert all(abs(hypot(*xy)-radius) < 1e-12 for xy in coords.values())
for value in (-.5, -.25, .25, .5):
    x, _ = on_plot(value, 0)
    _, y = on_plot(0, value)
    draw.line([(x,cy-9),(x,cy+9)], fill=GUIDE, width=3)
    draw.line([(cx-9,y),(cx+9,y)], fill=GUIDE, width=3)
for value in (-.25, .25):
    x, _ = on_plot(value, 0)
    text((x, cy+33), f'{value:.2f}'.replace('-', '−'), 31, SUBTLE)
for value in (-.5, .5):
    _, y = on_plot(0, value)
    if value > 0:
        text((cx+22, y-16), '0.5', 31, SUBTLE, anchor='lm')
    else:
        text((cx-21, y+27), '−0.5', 31, SUBTLE, anchor='rm')

dot((cx,cy), round(scale*radius), None, '#B9C8D3', 4)
arrow([(288,cy),(1460,cy)], '#566776', width=4)
arrow([(cx,970),(cx,181)], '#566776', width=4)
text((1470,cy-42), 'Real part', 39, SUBTLE, anchor='rm')
text((cx+30,185), 'Imaginary part', 39, SUBTLE, anchor='lm')
text((cx+23, cy+30), '0', 31, SUBTLE, anchor='lm')

c_x,c_y = on_plot(*coords['C major'])
f_x,f_y = on_plot(*coords['F minor'])
dashed_line((c_x,c_y-14), (f_x,f_y+15), MIRROR, width=4)
arrow([(f_x,f_y+34),(f_x,f_y+15)], MIRROR, width=4, tip=14)
for y, label in [(686, 'Reflect across'), (721, 'the real axis')]:
    text((c_x+24, y), label, 35, SUBTLE, anchor='lm')

angle = atan2(coords['C major'][1], coords['C major'][0])
angles = [angle - j*pi/180 for j in range(3,58,2)]
arc = [on_plot(radius*cos(a), radius*sin(a)) for a in angles]
arrow(arc, MAJOR, width=6, tip=20)
text((442, 646), '60° clockwise', 37, MAJOR, True, 'rm')
text((442, 687), '+2 semitones', 33, SUBTLE, anchor='rm')

placement = {
    'C major': (-21, 47, 'rm'),
    'D major': (-21, -20, 'rm'),
    'F minor': (-20, -35, 'rm'),
    'C minor': (24, 28, 'lm'),
}
for name, xy in coords.items():
    x,y = on_plot(*xy)
    color = MAJOR if 'major' in name else MINOR
    dot((x,y), 15, color, 'white', 3)
    dx, dy, anchor = placement[name]
    text((x+dx,y+dy), name, 44, color, bold=True, anchor=anchor)
text((849, 1036), 'All four points are equally far from the origin (|X[1]| ≈ 0.518).', 40, SUBTLE)
save(image, 'DFT_X1_Complex_Plane.png')

