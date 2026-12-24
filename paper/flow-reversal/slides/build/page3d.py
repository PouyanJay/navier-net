import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib

# upper half of each traced outline (nose tip -> root), 61 stations: [x, half-width] in micrometres, frames 1 to 11
idx = np.linspace(0, 320, 61).round().astype(int)
prof = [[[round(float(x), 1), round(abs(float(y)), 1)] for x, y in lib.OUT[k][idx]] for k in range(11)]
for p in prof:
    p[0][1] = 0.0; p[-1][1] = 0.0
data = json.dumps(prof, separators=(',', ':'))

html = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Growing bubble in the microchannel, 3D view</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  html, body { margin: 0; height: 100%; background: #FBF9F5; color: #283044; font-family: Inter, "Helvetica Neue", Arial, sans-serif; overflow: hidden; }
  #stage { position: fixed; inset: 0; }
  canvas { display: block; width: 100%; height: 100%; touch-action: none; cursor: grab; }
  .tag { position: fixed; margin: 0; font-size: clamp(13px, 1.5vw, 22px); font-weight: 600; padding: 0.3em 0.8em; border-radius: 999px; pointer-events: none; white-space: nowrap; transform: translate(-50%, -50%); }
  #bar { position: fixed; left: 50%; bottom: 3%; transform: translateX(-50%); display: flex; align-items: center; gap: 1em; background: #FFFEFB; border: 1px solid #E6DFD2; border-radius: 999px; padding: 0.5em 1.2em; font-size: clamp(13px, 1.5vw, 22px); }
  #bar button { font: inherit; font-weight: 600; color: #283044; background: #E1DAF4; border: 0; border-radius: 999px; padding: 0.35em 1em; cursor: pointer; }
  #bar input { width: 22vw; accent-color: #8D7CC6; }
  #read { min-width: 19em; white-space: nowrap; font-variant-numeric: tabular-nums; }
  #hint { position: fixed; right: 2%; top: 3%; margin: 0; font-size: clamp(12px, 1.3vw, 20px); color: #666F88; }
  #note { position: fixed; left: 2%; top: 3%; margin: 0; max-width: 62%; font-size: clamp(12px, 1.3vw, 20px); line-height: 1.35; color: #666F88; }
  #err { position: fixed; inset: 0; display: none; align-items: center; justify-content: center; font-size: 20px; padding: 2em; text-align: center; }
</style>
</head>
<body>
<div id="stage"></div>
<p class="tag" id="t-in" style="background:#D6E4F6;color:#3E6AA8">liquid in</p>
<p class="tag" id="t-floor" style="background:#FADCC8;color:#B05428">heated floor</p>
<p class="tag" id="t-bub" style="background:#E1DAF4;color:#6553A3">vapor bubble</p>
<p class="tag" id="t-root" style="background:#FFFEFB;color:#283044;border:1px solid #E6DFD2">root: fixed at the cavity</p>
<p class="tag" id="t-pinch" style="background:#F6E9BC;color:#8A6A12">pinch-off: the neck closes</p>
<p class="tag" id="t-det" style="background:#E1DAF4;color:#6553A3">detached bubble</p>
<p id="note">Up to 5.0 ms the shape follows the filmed outlines. The break happens between two images, so it is drawn as an illustration.</p>
<p id="hint">drag to turn</p>
<div id="bar"><button id="play" type="button">Pause</button><input id="time" type="range" min="0" max="5.5" step="0.005" value="0" aria-label="Time"><span id="read"></span></div>
<p id="err">The 3D library could not be loaded. The drawing on the previous slide shows the same setup.</p>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function () {
  if (!window.THREE) { document.getElementById('err').style.display = 'flex'; return; }
  var F = __DATA__;                                        // 11 frames x 61 stations [x, half-width], nose -> root
  var S = 0.01, LEN = 2400, W = 300, H = 150;              // micrometres to scene units
  var N = F[0].length, M = 32, NK = 30;                    // stations, points per ring, station of the neck in frame 11
  var T = 5.5, TB = 5.2;                                   // period of the cycle and time of the break, ms
  var stage = document.getElementById('stage');
  var renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  stage.appendChild(renderer.domElement);
  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(30, 2, 0.1, 200);
  var root = new THREE.Group(); scene.add(root);
  root.position.set(-LEN * S / 2, 0, 0);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xe8dfd0, 0.95));
  var sun = new THREE.DirectionalLight(0xffffff, 0.55); sun.position.set(4, 10, 6); scene.add(sun);

  function box(w, h, d, color, opacity) {
    return new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshLambertMaterial({ color: color, transparent: opacity < 1, opacity: opacity, depthWrite: opacity >= 1 }));
  }
  var wallT = 0.25, L = LEN * S, Wd = W * S, Hd = H * S;
  var floor = new THREE.Mesh(new THREE.BoxGeometry(L, wallT, Wd + 2 * wallT), new THREE.MeshBasicMaterial({ color: 0xF8DCCB })); floor.position.set(L / 2, -wallT / 2, 0); root.add(floor);
  // hot zone of the floor, from the cavity (233 um) to 600 um, and the cavity itself
  var hot = new THREE.Mesh(new THREE.PlaneGeometry((600 - 233) * S, Wd), new THREE.MeshBasicMaterial({ color: 0xE9A37C }));
  hot.rotation.x = -Math.PI / 2; hot.position.set((233 + 600) / 2 * S, 0.004, 0); root.add(hot);
  var cav = new THREE.Mesh(new THREE.CircleGeometry(0.14, 24), new THREE.MeshBasicMaterial({ color: 0x283044 }));
  cav.rotation.x = -Math.PI / 2; cav.position.set(233 * S, 0.008, 0); root.add(cav);
  var liquid = box(L, Hd, Wd, 0xBFD5F0, 0.10); liquid.position.set(L / 2, Hd / 2, 0); liquid.renderOrder = 1; root.add(liquid);
  [-1, 1].forEach(function (sg) {
    var w = box(L, Hd, wallT, 0xC3C9D6, 0.28); w.position.set(L / 2, Hd / 2, sg * (Wd + wallT) / 2); w.renderOrder = 3; root.add(w);
  });
  var cover = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L, Hd, Wd)), new THREE.LineBasicMaterial({ color: 0x9AA3B8 }));
  cover.position.set(L / 2, Hd / 2, 0); root.add(cover);
  [-0.9, 0, 0.9].forEach(function (z) {
    root.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-2.6, Hd / 2, z), 2.2, 0x5B8DCB, 0.6, 0.36));
  });

  // ---- the bubble: a body round about the centre axis, flattened where it meets the floor and the cover ----
  var RMAX = H / 2 - 5;                                    // largest radius across the depth (a thin liquid film stays on the walls)
  function makeBody() {
    var geo = new THREE.BufferGeometry(), pos = new Float32Array(N * M * 3), ind = [];
    for (var i = 0; i < N - 1; i++) for (var j = 0; j < M; j++) {
      var a = i * M + j, b = i * M + (j + 1) % M, c = a + M, d = b + M;
      ind.push(a, c, b, b, c, d);
    }
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setIndex(ind);
    var mat = new THREE.MeshPhongMaterial({ color: 0xA999E0, transparent: true, opacity: 0.93, shininess: 70, specular: 0xffffff });
    var m = new THREE.Mesh(geo, mat); m.renderOrder = 2; m.frustumCulled = false; root.add(m); return m;
  }
  function fill(mesh, P) {
    var pos = mesh.geometry.attributes.position.array, q = 0;
    for (var i = 0; i < N; i++) {
      var x = P[i][0] * S, a = Math.max(0, P[i][1]), r = Math.min(a, RMAX);
      for (var j = 0; j < M; j++) {
        var th = 2 * Math.PI * j / M, c = Math.cos(th), k = Math.max(-1, Math.min(1, 3 * c));
        pos[q++] = x; pos[q++] = Hd / 2 + r * Math.sin(th) * S; pos[q++] = (r * c + (a - r) * k) * S;
      }
    }
    mesh.geometry.attributes.position.needsUpdate = true; mesh.geometry.computeVertexNormals();
  }
  var bodyA = makeBody(), bodyB = makeBody();
  function mix(A, B, f) { var o = []; for (var i = 0; i < N; i++) o.push([A[i][0] + (B[i][0] - A[i][0]) * f, A[i][1] + (B[i][1] - A[i][1]) * f]); return o; }
  function smooth(u) { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); }
  function resample(P, i0, i1) {                           // 61 stations between stations i0 and i1
    var o = [];
    for (var i = 0; i < N; i++) { var s = i0 + (i1 - i0) * i / (N - 1), k = Math.min(N - 2, Math.floor(s)), f = s - k; o.push([P[k][0] + (P[k + 1][0] - P[k][0]) * f, P[k][1] + (P[k + 1][1] - P[k][1]) * f]); }
    return o;
  }
  function necking(t) {                                    // 5.0 ms to the break: the growth goes on and the neck closes
    var u = (t - 5.0) / (TB - 5.0), P = [];
    for (var i = 0; i < N; i++) {
      var g = 1 - Math.pow(u, 1.5) * Math.exp(-Math.pow((i - NK) / 5.5, 2));
      P.push([F[10][i][0] + (F[10][i][0] - F[9][i][0]) * 0.5 * u, Math.max(0, F[10][i][1] * g)]);
    }
    return P;
  }
  var BREAK = necking(TB), REM = resample(BREAK, NK, N - 1), HEAD = resample(BREAK, 0, NK);
  REM[0][1] = 0; HEAD[N - 1][1] = 0;
  var NOSE0 = BREAK[0][0], PINCH = BREAK[NK][0];
  function attached(t) {                                   // the bubble that stays at the cavity
    if (t <= 5.0) { var k = Math.min(9, Math.floor(t / 0.5)); return mix(F[k], F[k + 1], t / 0.5 - k); }
    if (t <= TB) return necking(t);
    return mix(REM, F[0], smooth((t - TB) / (T - TB)));    // the remnant relaxes to the shape of frame 1: the cycle repeats
  }
  function detached(tau) {                                 // the part that left, tau = time since the break, ms
    var nose = NOSE0 + 750 * Math.min(tau, 0.3) + 350 * Math.max(0, tau - 0.3), e = smooth(tau / 0.3);
    var R = 118, Lc = 400, rear = PINCH + (nose - Lc - PINCH) * e, P = [];
    for (var i = 0; i < N; i++) {
      var u = i / (N - 1), xc = nose - u * Lc, d = Math.max(0, Math.abs(xc - (nose - Lc / 2)) - (Lc / 2 - R));
      var ac = R * Math.sqrt(Math.max(0, 1 - d * d / (R * R)));
      var x0 = HEAD[i][0] + (nose - NOSE0);               // the head as it was at the break, carried along
      P.push([x0 + (xc - x0) * e, HEAD[i][1] + (ac - HEAD[i][1]) * e]);
    }
    P[0][1] = 0; P[N - 1][1] = 0;
    return { P: P, nose: nose, rear: rear };
  }
  var state = { nose: 0, pinchX: 0, det: null };
  function setTime(t) {
    var P = attached(t); fill(bodyA, P); state.nose = P[0][0];
    var tau = ((t - TB) % T + T) % T, D = detached(tau), fade = 1 - smooth((D.nose - 2250) / 300);
    bodyB.visible = fade > 0.02; bodyB.material.opacity = 0.93 * fade;
    if (bodyB.visible) fill(bodyB, D.P);
    state.det = bodyB.visible && fade > 0.5 ? (D.nose + D.rear) / 2 : null;
    state.pinchX = (t > 5.0 && t < T) ? (t <= TB ? P[NK][0] : PINCH) : null;
    var txt = t.toFixed(2) + ' ms  ·  ';
    if (t <= 5.0) txt += 'frame ' + (Math.round(t / 0.5) + 1);
    else if (t <= TB) txt += 'the neck closes (not filmed)';
    else txt += 'the bubble has broken (not filmed)';
    document.getElementById('t-pinch').textContent = t <= TB ? 'pinch-off: the neck closes' : 'pinch-off: the bubble breaks here';
    document.getElementById('read').textContent = txt;
  }

  var az = -0.5, el = 0.7, dist = 34, drag = null, auto = true, playing = true, t = 0, last = 0;
  function place() {
    camera.position.set(dist * Math.sin(az) * Math.cos(el), dist * Math.sin(el), dist * Math.cos(az) * Math.cos(el));
    camera.lookAt(0, -0.8, 0);
  }
  function resize() {
    var w = stage.clientWidth, h = stage.clientHeight; renderer.setSize(w, h, false);
    camera.aspect = w / h; dist = 32 / Math.min(1, camera.aspect / 2.3); camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize); resize();
  var cv = renderer.domElement;
  cv.addEventListener('pointerdown', function (e) { drag = { x: e.clientX, y: e.clientY }; auto = false; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; });
  cv.addEventListener('pointermove', function (e) { if (!drag) return; az -= (e.clientX - drag.x) * 0.006; el = Math.max(0.12, Math.min(1.45, el + (e.clientY - drag.y) * 0.005)); drag = { x: e.clientX, y: e.clientY }; });
  cv.addEventListener('pointerup', function () { drag = null; cv.style.cursor = 'grab'; });
  var slider = document.getElementById('time'), btn = document.getElementById('play');
  slider.addEventListener('input', function () { playing = false; btn.textContent = 'Play'; t = parseFloat(slider.value); setTime(t); });
  btn.addEventListener('click', function () { playing = !playing; btn.textContent = playing ? 'Pause' : 'Play'; });

  function label(id, v) {
    var elx = document.getElementById(id);
    if (!v) { elx.style.display = 'none'; return; }
    var p = v.clone().applyMatrix4(root.matrixWorld).project(camera);
    elx.style.display = 'block'; elx.style.left = ((p.x + 1) / 2 * stage.clientWidth) + 'px'; elx.style.top = ((1 - p.y) / 2 * stage.clientHeight) + 'px';
  }
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (still) { playing = false; auto = false; btn.textContent = 'Play'; t = 5.1; slider.value = t; }
  setTime(t);
  function frame(now) {
    var dt = Math.min(0.05, (now - last) / 1000 || 0); last = now;
    if (playing) { t += dt * (t > 4.9 ? 0.22 : 0.8); if (t >= T) t -= T; slider.value = t; setTime(t); }
    if (auto) az = -0.5 + 0.26 * Math.sin(now / 5200);
    place(); root.updateMatrixWorld(true); camera.updateMatrixWorld(true);
    label('t-in', new THREE.Vector3(-1.5, Hd + 0.9, 0));
    label('t-floor', new THREE.Vector3(L * 0.5, -0.2, Wd / 2 + 1.3));
    label('t-root', new THREE.Vector3(2.33, Hd + 1.5, -Wd / 2 - 0.4));
    label('t-bub', state.pinchX === null ? new THREE.Vector3((2.33 + state.nose * S) / 2 + 0.6, Hd + 1.1, 0) : null);
    label('t-pinch', state.pinchX === null ? null : new THREE.Vector3(state.pinchX * S, Hd + 1.2, 0));
    label('t-det', state.det === null ? null : new THREE.Vector3(state.det * S, Hd + 1.1, 0));
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  // for recording a video of the animation: set the time (ms) and the view angle by hand
  window.__rec = function (tt, a) { playing = false; auto = false; t = tt; az = a; slider.value = tt; setTime(tt); };
})();
</script>
</body>
</html>
'''
out = html.replace('__DATA__', data)
open('../page3d/index.html', 'w').write(out)
open('../deck/page3d.html', 'w').write(out)
print(len(out))
