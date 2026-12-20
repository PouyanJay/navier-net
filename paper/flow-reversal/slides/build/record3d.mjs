// Records one seamless loop of the 3D page as numbered PNG frames. usage: node record3d.mjs
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const require = createRequire('./apps/web/');
const { chromium } = require('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const FPS = 30, GROW = 7.0, PINCH = 5.5, TOTAL = GROW + PINCH;           // seconds
const n = Math.round(TOTAL * FPS);
let browser;
try { browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=metal', '--ignore-gpu-blocklist'] }); }
catch (e) { browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] }); }
const page = await browser.newPage({ viewport: { width: 960, height: 392 }, deviceScaleFactor: 2 });
await page.goto('file://' + path.join(here, '../page3d/index.html'));
await page.waitForFunction(() => typeof window.__rec === 'function', null, { timeout: 30000 });
await page.addStyleTag({ content: '#hint, #play, #time { display: none !important } #read { min-width: 0 !important }' });
for (let i = 0; i < n; i++) {
  const s = i / FPS;
  const t = s < GROW ? 5.0 * s / GROW : 5.0 + 0.5 * (s - GROW) / PINCH;
  const az = -0.5 + 0.26 * Math.sin(2 * Math.PI * s / TOTAL);
  await page.evaluate(([t, az]) => new Promise(r => { window.__rec(t, az); requestAnimationFrame(() => requestAnimationFrame(r)); }), [t, az]);
  await page.screenshot({ path: path.join(here, `../video/frames/f${String(i).padStart(4, '0')}.png`) });
}
await browser.close();
console.log(n, 'frames');
