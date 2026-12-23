// Later steps (One Piece pictures, card art stand-ins) rewrite some game files after sync.mjs wrote
// meta.json. The app checks each download against the size listed in meta.json, so recount them here.
import { readFile, writeFile } from 'node:fs/promises';
const OUT = process.argv[2] || 'public';
const meta = JSON.parse(await readFile(`${OUT}/meta.json`, 'utf8'));
for (const [game, info] of Object.entries(meta.games)) {
  try {
    const text = await readFile(`${OUT}/${game}.json`, 'utf8');
    JSON.parse(text);
    if (info.bytes !== text.length) console.log(`${game}: size ${info.bytes} -> ${text.length}`);
    info.bytes = text.length;
  } catch (e) { console.log(`${game}: ${e.message}`); }
}
await writeFile(`${OUT}/meta.json`, JSON.stringify(meta));
console.log('meta.json sizes checked');
