// Simülatörü kare kare çalıştırıp video/ klasörüne MP4 yazar. Sunucu açık olmalı.
// Kullanım: node araclar/video_uret.js <senaryo> [port] [deneme: en çok kare]
const { spawn } = require('child_process'), path = require('path'), os = require('os'), fs = require('fs');
const [sid = 'final_01', port = '8000', enCok = '0'] = process.argv.slice(2);
const KOK = path.join(__dirname, '..'), FPS = 25, GRAFIK_SN = 8, GECIS_SN = 163;
const cikti = path.join(KOK, 'video', +enCok ? 'deneme.mp4' : `BOGAZ_AI_${sid}.mp4`);
const profil = fs.mkdtempSync(path.join(os.tmpdir(), 'bogaz_video_'));
const ch = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', ['--headless=new', '--remote-debugging-port=9377', '--user-data-dir=' + profil,
  '--window-size=1600,900', '--enable-unsafe-swiftshader', '--hide-scrollbars', '--no-first-run', 'about:blank']);
const bekle = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  let sekme;
  for (let i = 0; i < 60 && !sekme; i++) { try { sekme = (await (await fetch('http://127.0.0.1:9377/json')).json()).find(t => t.type === 'page'); } catch { } await bekle(300); }
  const ws = new WebSocket(sekme.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let n = 0; const w = new Map(), hata = [];
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) { w.get(d.id)(d.result || d.error); w.delete(d.id); } else if (d.method === 'Runtime.exceptionThrown') hata.push(d.params.exceptionDetails.exception?.description); };
  const c = (method, params = {}) => new Promise(r => { w.set(++n, r); ws.send(JSON.stringify({ id: n, method, params })); });
  const ev = async e => { const r = await c('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || 'JS hatası'); return r.result?.value; };
  await c('Runtime.enable'); await c('Page.enable');
  await c('Emulation.setDeviceMetricsOverride', { width: 1600, height: 900, deviceScaleFactor: 1, mobile: false });
  await c('Page.navigate', { url: `http://127.0.0.1:${port}/` });
  for (let i = 0; i < 600; i++) { try { if (await ev('typeof scenario!=="undefined" && !!scenario && landmarkAnchors.length>5')) break; } catch { } await bekle(100); }
  await ev(`loadScenario(${JSON.stringify(sid)})`);
  const top = await ev(`(() => {
    const s = document.createElement('style');
    s.textContent = \`.topbar, .loc-bar, .enc-tools, #encExpandButton { display: none !important; }
      .workspace { grid-template-columns: 285px 1fr 500px !important; }
      #encCanvas { height: 560px !important; }
      .side-panel { overflow: hidden !important; padding-bottom: 46px !important; }
      #videoBant { position: fixed; left: 0; right: 0; bottom: 0; height: 40px; z-index: 99999; background: #061426; color: #e2e8f0; font: 600 17px Inter, sans-serif;
        display: flex; align-items: center; justify-content: space-between; padding: 0 22px; border-top: 1px solid #1e3a5f; }
      #videoBant b { color: #fbbf24; font-size: 20px; }\`;
    document.head.appendChild(s);
    const b = document.createElement('div'); b.id = 'videoBant'; document.body.appendChild(b);
    [...document.querySelectorAll('.side-panel.right .card')].find(k => k.textContent.includes('ANOMAL')).style.display = 'none';
    return scenario.iz[scenario.iz.length - 1][0] - scenario.iz[0][0];
  })()`);
  const hiz = Math.ceil(top / GECIS_SN / 5) * 5, gecis = Math.ceil(top / hiz * FPS), toplam = gecis + GRAFIK_SN * FPS;
  await bekle(500); await ev('resizeENCMap(); encTakipEt(); encZoom(0.8)');
  // saat artık bizde: her kare tam 1/FPS sn
  await ev(`(() => {
    window.__z = performance.now() + 100; window.__kare = null;
    window.requestAnimationFrame = f => { window.__kare = f; return 1; };
    return new Promise(r => setTimeout(r, 300));
  })()`);
  await ev(`(() => {
    setCamera('bridge'); scenario.T = scenario.iz[0][0]; isPaused = false; simSpeed = ${hiz}; sonKare = lastTime = __z;
    speedNow.textContent = hudSpeed.textContent = '${hiz}x';
    window.__adim = kam => {
      if (kam && cameraMode !== kam) setCamera(kam);
      __z += ${1000 / FPS}; const f = __kare; f(__z);
      for (const a of document.getAnimations()) { a.pause(); a.currentTime = __z; }
      const t = Math.round(scenario.T - scenario.iz[0][0]), iki = v => String(v).padStart(2, '0');
      videoBant.innerHTML = '<span>BOĞAZ-AI · senaryo ' + scenario.id + '</span><span>Hız çarpanı <b>${hiz}x</b></span><span>Geçen süre ' + iki(t / 3600 | 0) + ':' + iki((t / 60 | 0) % 60) + ':' + iki(t % 60) + '</span>';
    };
  })()`);
  await ev(`(() => { simSpeed = 0; for (let i = 0; i < 80; i++) __adim('bridge'); simSpeed = ${hiz}; })()`);   // kamera yerine otursun
  console.log(`${sid}: ${top} sn geçiş, ${hiz}x, ${toplam} kare, ${(toplam / FPS).toFixed(1)} sn video`);
  const py = spawn(path.join(KOK, '.venv/Scripts/python.exe'), ['-X', 'utf8', path.join(__dirname, 'video_kodla.py'), cikti, FPS], { stdio: ['pipe', 'inherit', 'inherit'] });
  const son = +enCok || toplam, adim = +enCok ? Math.floor(toplam / son) : 1, t0 = Date.now();
  for (let i = 0, k = 0; i < toplam && k < son; i++) {
    const o = i / gecis, kam = (o > 0.27 && o < 0.35) || (o > 0.62 && o < 0.69) ? 'drone' : 'bridge';
    if (i === gecis) await ev('grafikAc()');
    await ev(`__adim('${kam}')`);
    if (i % adim) continue;
    const kare = Buffer.from((await c('Page.captureScreenshot', { format: 'jpeg', quality: 92 })).data, 'base64'), u = Buffer.alloc(4);
    u.writeUInt32LE(kare.length); py.stdin.write(u); if (!py.stdin.write(kare)) await new Promise(r => py.stdin.once('drain', r));
    if (++k % 250 === 0) console.log(`${k}/${son} kare, ${((Date.now() - t0) / k).toFixed(0)} ms/kare`);
  }
  py.stdin.end(); await new Promise(r => py.on('close', r));
  console.log('JS hataları:', hata.length ? hata : 'yok');
  ws.close(); ch.kill(); await bekle(1500); try { fs.rmSync(profil, { recursive: true, force: true }); } catch { }
  process.exit(hata.length ? 1 : 0);
})().catch(e => { console.error(e); ch.kill(); process.exit(1); });
