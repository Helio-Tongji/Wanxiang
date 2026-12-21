"""可选图表。数据来自 compare_models.py，绘图额外需要 Pillow 与中文字体。"""
from pathlib import Path
import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

font = os.environ.get('CJK_FONT', 'C:/Windows/Fonts/msyh.ttc')
bold = 'C:/Windows/Fonts/msyhbd.ttc'
navy, slate, aqua, orange, rule = '#11283F', '#475D72', '#00776C', '#BC501C', '#D9E4EA'
im = Image.new('RGB', (1800, 1150), 'white')
draw = ImageDraw.Draw(im)


def label(x, y, s, size=26, color=navy, strong=False, anchor='lt'):
    face = bold if strong and Path(bold).exists() else font
    draw.text((x, y), str(s), font=ImageFont.truetype(face, size), fill=color, anchor=anchor)


def line(points, color=rule, w=2):
    draw.line(points, fill=color, width=w, joint='curve')


label(76, 52, '第三题    /    次日光伏功率预测', 26, aqua, True)
label(76, 108, '五个时段中有四个改善，11 月的非重叠样本略有退步', 46, navy, True)
label(76, 193, '每期按 8 天分块，前 7 天预测第 8 天。三站共 12 例，计入夜间。柱长表示 nMAE，越短越好。', 28, slate)
data = pd.read_csv('../assignment/results/task3/comparison/cases.csv')
sparse = data[data.nonoverlap]
for j, (title, col) in enumerate([('M6 原版', orange), ('M7 改进', aqua)]):
    x = 1300 + 215*j
    line([(x, 278), (x+42, 278)], col, 15)
    label(x+58, 278, title, 25, col, True, 'lm')
label(78, 279, '首个历史日', 25, slate, anchor='lm')
for i, (start, b) in enumerate(sparse.groupby('start')):
    y = 339 + 69*i
    label(78, y, start.replace('-', '/'), 26, navy, True, 'lm')
    for j, (col, k) in enumerate([(orange, 'teammate'), (aqua, 'new')]):
        v = b[k].mean()
        x = 273 + 390*v
        yp = y - 14 + 28*j
        line([(273, yp), (x, yp)], col, 17)
        label(x+14, yp, f'{v:.3f}%', 22, col, True, 'lm')
line([(76, 673), (1724, 673)])
curves = pd.read_csv('../assignment/results/task3/comparison/curves_mw.csv')
for i, (site, day, ymax) in enumerate([('B', '2025-12-07', 6), ('C', '2025-12-15', 16)]):
    x = 76+i*869
    b = curves[(curves.site == site) & (curves.day == day)]
    a = sparse[(sparse.site == site) & (sparse.day == day)].iloc[0]
    label(x, 710, f'{site} 站   {day[5:].replace("-", "/")}     {a.teammate:.3f}% → {a.new:.3f}%', 31, navy, True)
    for val in [0, ymax//2, ymax]:
        y = 1015-200*val/ymax
        line([(x+60, y), (x+761, y)])
        label(x+41, y, val, 21, slate, anchor='rm')
    label(x, 761, 'MW', 20, slate)
    for t in [6,9,12,15,18]:
        label(x+60+701*(t-6)/12, 1032, f'{t:02d}:00', 21, slate, anchor='mt')
    for name, color in [('teammate', orange), ('new', aqua), ('actual', navy)]:
        line([(x+60+701*j/48, 1015-200*v/ymax) for j, v in enumerate(b[name].iloc[24:73])], color, 5)
for j, (title, col) in enumerate([('实测功率', navy), ('M6 原版', orange), ('M7 改进', aqua)]):
    x = 80+j*210
    line([(x, 1100), (x+45, 1100)], col, 6)
    label(x+61, 1100, title, 23, col, True, 'lm')
label(1720, 1100, '曲线仅展示白天，两站纵轴量程不同。公开数据本地验证。', 23, slate, anchor='rm')
im.save('../assignment/figures/task3_comparison.png')
