"""Simülatörün sunucusuz (statik) sürümünü docs/ klasörüne kurar; GitHub Pages gibi yerlerde çalışır.

Yerel sunucu açıkken:  python araclar/site_kur.py
Ham AIS günleri siteye konmaz; yalnız senaryolar, anomali örnekleri ve her günden bir geçiş konur.
"""
import gzip, json, shutil, urllib.request
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
SITE, SUNUCU = KOK / "docs", "http://127.0.0.1:8000"


def al(yol):
    istek = urllib.request.Request(SUNUCU + yol, headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(istek) as r:
        b = r.read()
        return gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b


def yaz(yol, veri=None):
    p = SITE / (yol.lstrip("/") + ".json.gz")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(gzip.compress(veri if veri is not None else al(yol), 9, mtime=0))


shutil.rmtree(SITE, ignore_errors=True)
SITE.mkdir()
for yol in ("/api/status", "/api/scenarios", "/api/kiyi", "/api/harita", "/api/eksen", "/api/analiz", "/api/anomalies"):
    yaz(yol)
for sid in json.loads(al("/api/scenarios"))["scenarios"]:
    yaz(f"/api/scenario/{sid}")
    yaz(f"/api/demo/serit/{sid}")
for a in json.loads(al("/api/anomalies"))["anomalies"]:
    yaz(f"/api/anomali/{a['anomaly_id']}")
gunler = json.loads(al("/api/ais"))["gunler"]
for g in gunler:
    g["gecisler"] = g["gecisler"][:1]
    for k in g["gecisler"]:
        yaz(f"/api/ais/{k['id']}")
yaz("/api/ais", json.dumps({"gunler": gunler}).encode())
shutil.copytree(KOK / "yerel", SITE / "yerel")
shutil.copytree(KOK / "sunum" / "grafikler", SITE / "grafikler")

html = (KOK / "bogaz_ai_istanbul_3d_simulator_v6.html").read_text(encoding="utf-8")
for eski, yeni in (("const API = location.protocol === 'file:' ? 'http://127.0.0.1:8000' : '';", "const API = '.';"),
                   ("${location.protocol === 'file:' ? 'http://127.0.0.1:8000' : ''}/api/kiyi", "./api/kiyi")):
    assert html.count(eski) == 1, eski
    html = html.replace(eski, yeni)
html = html.replace('"/yerel/', '"yerel/').replace("'/yerel/", "'yerel/")
bas = """<script>
// Sunucusuz sürüm: ./api/... istekleri önceden hazırlanmış .json.gz dosyalarından yanıtlanır
(() => {
  const asil = window.fetch.bind(window);
  window.fetch = async (u, s) => {
    if (typeof u !== 'string' || !u.startsWith('./api/')) return asil(u, s);
    const r = await asil(u + '.json.gz');
    if (!r.ok) return new Response(JSON.stringify({ detail: 'Bu veri çevrimiçi sürümde yok' }), { status: r.status });
    return new Response(r.body.pipeThrough(new DecompressionStream('gzip')), { headers: { 'Content-Type': 'application/json' } });
  };
})();
</script>
"""
i = html.index("<head>") + len("<head>")
(SITE / "index.html").write_text(html[:i] + "\n" + bas + html[i:], encoding="utf-8")
(SITE / ".nojekyll").write_text("")
boyut = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
print(f"docs/ hazır: {boyut / 1e6:.0f} MB, {sum(1 for p in SITE.rglob('*') if p.is_file())} dosya")
