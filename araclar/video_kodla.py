"""stdin'den uzunluk önekli JPEG kareleri okur, H.264 MP4 yazar. Kullanım: video_kodla.py cikti.mp4 fps"""
import io, struct, sys
from fractions import Fraction
import warnings; warnings.filterwarnings("ignore")
import av

yol, fps = sys.argv[1], int(sys.argv[2])
kap = av.open(yol, "w", options={"movflags": "faststart"})
akis, n, gir = None, 0, sys.stdin.buffer
while True:
    b = gir.read(4)
    if len(b) < 4:
        break
    veri = gir.read(struct.unpack("<I", b)[0])
    with av.open(io.BytesIO(veri), format="mjpeg") as r:
        kare = next(r.decode(video=0))
    if akis is None:
        akis = kap.add_stream("libx264", rate=fps)
        akis.width, akis.height, akis.pix_fmt = kare.width // 2 * 2, kare.height // 2 * 2, "yuv420p"
        akis.options = {"crf": "25", "preset": "medium", "maxrate": "6M", "bufsize": "12M"}
    k = kare.reformat(akis.width, akis.height, "yuv420p")
    k.pts, k.time_base = n, Fraction(1, fps)
    for p in akis.encode(k):
        kap.mux(p)
    n += 1
for p in akis.encode():
    kap.mux(p)
kap.close()
print(f"{yol}: {n} kare, {n / fps:.1f} sn")
