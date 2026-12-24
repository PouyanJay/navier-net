"""Contact sheets of a PDF: python contact.py file.pdf outprefix [dpi] [cols] [rows]"""
import subprocess, sys, glob, os, tempfile
from PIL import Image
pdf, out = sys.argv[1], sys.argv[2]
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 50
cols = int(sys.argv[4]) if len(sys.argv) > 4 else 5
rows = int(sys.argv[5]) if len(sys.argv) > 5 else 2
d = tempfile.mkdtemp()
subprocess.run(["pdftoppm", "-r", str(dpi), "-png", pdf, d + "/p"], check=True, stderr=subprocess.DEVNULL)
files = sorted(glob.glob(d + "/p-*.png"))
per = cols * rows
for s in range(0, len(files), per):
    ims = [Image.open(f).convert("RGB") for f in files[s:s + per]]
    w = max(i.width for i in ims); h = max(i.height for i in ims)
    sheet = Image.new("RGB", (cols * (w + 6), rows * (h + 6)), (120, 120, 120))
    for k, im in enumerate(ims):
        sheet.paste(im, ((k % cols) * (w + 6) + 3, (k // cols) * (h + 6) + 3))
    sheet.save("%s_%02d.png" % (out, s // per + 1))
print(len(files))
