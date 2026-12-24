import fs from 'node:fs';
const names = process.argv.slice(2);
const out = {};
for (const n of names) {
  const m = await import(`./node_modules/@hugeicons/core-free-icons/dist/esm/${n}.js`);
  out[n] = m.default;
}
fs.writeFileSync('../build/icons.json', JSON.stringify(out));
console.log(Object.keys(out).length, 'icons');
