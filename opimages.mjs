// One Piece card pictures without the "SAMPLE" stamp.
// TCGplayer often lists One Piece cards with Bandai's preview pictures, which are stamped "SAMPLE".
// This matches each TCGplayer One Piece card to its picture on Bandai's official card list, so the app
// (and the art scanner) can use the clean picture instead. Matching uses the card number plus the name,
// with alternate arts told apart by TCGplayer's "(Parallel)" style labels. The community card database at
// optcgapi.com supplies each card's official image id (OP01-001, OP01-001_p1, ...).
//
// Newer cards that the community database doesn't have yet are read from Bandai's card list pages.
//
// Adds to <out>/onepiece.json: img: { url: 'https://…/{id}.png', map: { "<tcgplayer id>": "<image id>" } }

import { readFile, writeFile } from 'node:fs/promises';

const OUT = process.argv[2] || 'public';
const UA = 'CardBinderPriceSync/1.0 (personal collection app)';
const API = 'https://optcgapi.com/api/';
const ASIA = 'https://asia-en.onepiece-cardgame.com';
// Bandai's official English card list keeps one picture per image id. Tried in order; the first that works is used.
const PATTERNS = [
  'https://en.onepiece-cardgame.com/images/cardlist/card/{id}.png',
  'https://en.onepiece-cardgame.com/images/cardlist/card/{id}.jpg',
  'https://en.onepiece-cardgame.com/images/cardlist/card/{id}.webp',
];

async function json(url) {
  const r = await fetch(url, { headers: { 'User-Agent': UA } });
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
  return r.json();
}
async function works(url) {
  try {
    const r = await fetch(url, { method: 'GET', headers: { 'User-Agent': UA, Range: 'bytes=0-1023' } });
    const type = r.headers.get('content-type') || '';
    return r.ok && type.startsWith('image/');
  } catch { return false; }
}

// "Roronoa Zoro (001) (Parallel)" -> { base: 'roronoazoro', tags: 'parallel' }
function parse(name) {
  const tags = [...name.matchAll(/\(([^)]*)\)/g)].map((m) => m[1].toLowerCase()).filter((t) => !/^\d+$/.test(t));
  const base = name.replace(/\([^)]*\)/g, '').toLowerCase().replace(/[^a-z0-9]/g, '');
  return { base, tags: tags.map((t) => t.replace(/[^a-z0-9]/g, '')).sort().join('|') };
}

// Every card picture on Bandai's English card list: number -> image ids (OP17-119, OP17-119_p1, …).
async function bandaiList(site = 'https://en.onepiece-cardgame.com') {
  const out = new Map();
  const home = await (await fetch(`${site}/cardlist/`, { headers: { 'User-Agent': UA } })).text();
  const series = [...new Set([...home.matchAll(/<option[^>]*value="(\d{6})"/g)].map((m) => m[1]))];
  const add = (html) => {
    for (const m of html.matchAll(/data-src="[^"]*cardlist\/card\/(([A-Z0-9]+-[A-Z0-9]+)(?:_[a-z0-9]+)?)\.png[^"]*"/g)) {
      if (!out.has(m[2])) out.set(m[2], new Set());
      out.get(m[2]).add(m[1]);
    }
  };
  add(home);
  for (const id of series) {
    await new Promise((r) => setTimeout(r, 400)); // gentle: one page at a time
    try { add(await (await fetch(`${site}/cardlist/?series=${id}`, { headers: { 'User-Agent': UA } })).text()); } catch {}
  }
  console.log(`Bandai card list (${site}): ${series.length} series, ${out.size} card numbers`);
  return out;
}

async function main() {
  const data = JSON.parse(await readFile(`${OUT}/onepiece.json`, 'utf8'));
  const cards = data.cards ?? [];
  const lists = [];
  for (const ep of ['allSetCards/', 'allSTCards/', 'allPromoCards/', 'allDonCards/']) {
    try { lists.push(...(await json(API + ep))); console.log(`optcgapi ${ep}: ok`); }
    catch (e) { console.log(`optcgapi ${ep}: ${e.message}`); }
  }
  console.log(`optcgapi entries: ${lists.length}`);
  let bandai = new Map();
  try { bandai = await bandaiList(); } catch (e) { console.log('Bandai card list skipped:', e.message); }
  if (!lists.length && !bandai.size) throw new Error('No official image ids found');

  // Official image id for each (number, name) pair.
  const byKey = new Map();
  const byNum = new Map();
  for (const e of lists) {
    const num = String(e.card_set_id || '').toUpperCase();
    const id = e.card_image_id;
    if (!num || !id) continue;
    const { base, tags } = parse(String(e.card_name || ''));
    byKey.set(`${num}#${base}#${tags}`, id);
    if (!byNum.has(num)) byNum.set(num, new Set());
    byNum.get(num).add(id);
  }

  // Which address pattern does Bandai's site use?
  let url = null;
  const probe = lists.find((e) => e.card_image_id)?.card_image_id ?? 'OP01-001';
  for (const p of PATTERNS) {
    const ok = await works(p.replace('{id}', probe));
    console.log(`pattern ${p}: ${ok ? 'works' : 'no'}`);
    if (ok) { url = p; break; }
  }
  if (!url) throw new Error("Couldn't find Bandai's picture address");

  const map = {};
  let exact = 0, single = 0, miss = 0;
  const misses = [];
  const left = [];
  for (const c of cards) {
    const [pid, name, , number] = c;
    const num = String(number || '').toUpperCase();
    if (!num) { miss++; continue; }
    const { base, tags } = parse(String(name));
    let id = byKey.get(`${num}#${base}#${tags}`);
    if (id) exact++;
    else {
      // Not in the community database: use Bandai's list when the choice is clear. A plain card gets the
      // plain picture; an alternate art only when Bandai has exactly one alternate for that number.
      const ids = new Set([...(byNum.get(num) ?? []), ...(bandai.get(num) ?? [])]);
      const plain = [...ids].filter((x) => x === num), alts = [...ids].filter((x) => x !== num);
      if (!tags && plain.length) { id = plain[0]; single++; }
      else if (tags && alts.length === 1) { id = alts[0]; single++; }
    }
    if (id) map[pid] = id;
    else { miss++; left.push({ pid, num, tags, name }); if (misses.length < 25) misses.push(`${num} ${name}`); }
  }
  // Still missing (usually the newest sets): Bandai's Asia English site often lists them first, same English cards.
  let asia = 0;
  if (left.length) {
    let list = new Map();
    try { list = await bandaiList(ASIA); } catch (e) { console.log('Asia card list skipped:', e.message); }
    const asiaUrl = url.replace('https://en.onepiece-cardgame.com', ASIA);
    for (const c of left) {
      const ids = [...(list.get(c.num) ?? [])];
      const plain = ids.filter((x) => x === c.num), alts = ids.filter((x) => x !== c.num);
      const id = !c.tags && plain.length ? plain[0] : c.tags && alts.length === 1 ? alts[0] : null;
      if (id) { map[c.pid] = asiaUrl.replace('{id}', id); asia++; miss--; }
    }
    if (asia) console.log(`  ${asia} more from the Asia English card list, e.g. ${Object.values(map).find((v) => String(v).startsWith('http'))}`);
  }
  // Spot-check a few matched pictures really exist.
  const sample = Object.values(map).filter((v) => !String(v).startsWith('http')).filter((_, i) => i % Math.max(1, Math.floor(Object.keys(map).length / 8)) === 0).slice(0, 8);
  let okCount = 0;
  for (const id of sample) {
    if (await works(url.replace('{id}', id))) okCount++;
    const r = await fetch(url.replace('{id}', id), { method: 'HEAD', headers: { 'User-Agent': UA } }).catch(() => null);
    if (r) console.log(`  ${id}: ${r.headers.get('content-length') ?? '?'} bytes`);
  }
  console.log(`One Piece cards: ${cards.length}; matched ${exact} by name, ${single} by number; ${miss} left on TCGplayer pictures`);
  console.log(`Spot check: ${okCount}/${sample.length} official pictures load`);
  console.log('Some unmatched:', misses.join(' · '));
  data.img = { url, map };
  await writeFile(`${OUT}/onepiece.json`, JSON.stringify(data));
  console.log(`Saved ${Object.keys(map).length} clean pictures into onepiece.json`);
}

main().catch((e) => { console.error('One Piece pictures skipped:', e.message); process.exit(0); });
