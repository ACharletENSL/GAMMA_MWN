"""A&A figure conventions for the Paper I figures (author 2026-12-14).

Every figure is printed at 17 cm (figure*, \\includegraphics[width=17cm]), saved as vector PDF with
embedded TrueType fonts, plus a 300 dpi PNG preview. `save` prints the printed width, the scale from
the saved size to 17 cm, and the smallest font and line width AT PRINT SCALE, so the figsizes can be
tuned until the scale is 1 and nothing falls below 7 pt / 0.8 pt.
"""
import os
import re
import subprocess

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.text import Text

AA_WIDTH_CM = 17.
AA_WIDTH_IN = AA_WIDTH_CM/2.54
MIN_FS, MIN_LW = 7., 0.8          # pt at print scale
PAD_IN = 0.02                     # crop: A&A asks to limit the empty space around the figures
# the checks allow 2 %: the saved width is tuned to 17 cm within that


def rc():
  matplotlib.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,       # embedded TrueType, not Type 3
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6,
    'savefig.facecolor': 'white',
  })


rc()


def _pdf_width_in(path):
  out = subprocess.run(['pdfinfo', path], capture_output=True, text=True).stdout
  w = re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts', out)
  return float(w.group(1))/72. if w else None


def _smallest(fig):
  """smallest visible font size and line width of the figure (pt, at the saved size)"""
  fs, lw = [], []
  for t in fig.findobj(Text):
    if t.get_visible() and t.get_text().strip() and t.get_figure() is not None:
      fs.append((t.get_fontsize(), t.get_text()[:30]))
  for l in fig.findobj(Line2D):
    if not l.get_visible() or l.get_linestyle() in ('None', '', ' ', 'none'):
      continue
    x = l.get_xdata(orig=False)
    if len(x) < 2:                                # tick marks and markers only
      continue
    lw.append((l.get_linewidth(), l.get_label()[:30]))
  return min(fs) if fs else (None, ''), min(lw) if lw else (None, '')


def save(fig, path, png_dpi=300):
  """save `path` (.pdf) and its .png preview; print the print-scale checks. Returns the PDF path."""
  base = os.path.splitext(path)[0]
  os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
  pdf, png = base + '.pdf', base + '.png'
  fig.savefig(pdf, bbox_inches='tight', pad_inches=PAD_IN)
  fig.savefig(png, dpi=png_dpi, bbox_inches='tight', pad_inches=PAD_IN)
  w = _pdf_width_in(pdf)
  scale = AA_WIDTH_IN/w if w else float('nan')
  (f, ft), (l, lt) = _smallest(fig)
  flag = lambda ok: '' if ok else '  <-- TOO SMALL'
  print(f'[aa_figstyle] {os.path.basename(pdf)}: saved {w*2.54:.2f} cm wide, scale to {AA_WIDTH_CM:g} cm = {scale:.3f}')
  print(f'[aa_figstyle]   smallest font {f*scale:.2f} pt ({ft!r}){flag(f*scale >= .98*MIN_FS)}')
  print(f'[aa_figstyle]   thinnest line {l*scale:.2f} pt ({lt!r}){flag(l*scale >= .98*MIN_LW)}')
  return pdf
