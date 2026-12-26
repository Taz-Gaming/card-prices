// Daily price job for Card Binder.
// Runs on GitHub Actions once a day, downloads TCGplayer prices from TCGCSV
// (politely: one pass, ~100 ms between requests), and writes small JSON files
// that the phone app downloads. Prices: TCGplayer market data via tcgcsv.com.

import { mkdir, writeFile } from 'node:fs/promises';

const ALL_GAMES = { pokemon: 3, onepiece: 68, magic: 1, yugioh: 2, lorcana: 71, naruto: 93 }; // TCGplayer category ids
// ONLY_GAMES=onepiece,lorcana limits a run to some games (for testing).
const GAMES = Object.fromEntries(Object.entries(ALL_GAMES).filter(([g]) => !process.env.ONLY_GAMES || process.env.ONLY_GAMES.split(',').includes(g)));
const BASE = 'https://tcgcsv.com/tcgplayer';
const UA = 'CardBinderPriceSync/1.0 (personal collection app)';
const OUT = process.argv[2] || 'public';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let requests = 0;

async function get(url, asText = false) {
  for (let attempt = 1; attempt <= 3; attempt++) {
    await sleep(120);
    requests++;
    try {
      const r = await fetch(url, { headers: { 'User-Agent': UA } });
      if (r.status === 429 || r.status === 403) {
        console.warn(`Throttled on ${url}, waiting 11 minutes`);
        await sleep(11 * 60 * 1000);
        continue;
      }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return asText ? await r.text() : await r.json();
    } catch (e) {
      console.warn(`Attempt ${attempt} failed for ${url}: ${e.message}`);
      if (attempt === 3) throw e;
      await sleep(3000 * attempt);
    }
  }
}

const ext = (p, key) => p.extendedData?.find((x) => x.name === key)?.value ?? '';
// Yu-Gi-Oh! card type as one letter (for the app's frame colours and Monster/Spell/Trap filters):
// N normal, E effect, F fusion, R ritual, Y synchro, X xyz, L link, P pendulum, S spell, T trap.
function ygoType(t) {
  if (!t) return '';
  if (/spell/i.test(t)) return 'S';
  if (/trap/i.test(t)) return 'T';
  if (/link/i.test(t)) return 'L';
  if (/xyz/i.test(t)) return 'X';
  if (/synchro/i.test(t)) return 'Y';
  if (/fusion/i.test(t)) return 'F';
  if (/ritual/i.test(t)) return 'R';
  if (/pendulum/i.test(t)) return 'P';
  if (/normal/i.test(t)) return 'N';
  if (/monster|effect/i.test(t)) return 'E';
  return '';
}
const money = (n) => (typeof n === 'number' && isFinite(n) ? Math.round(n * 100) / 100 : null);

async function syncGame(game, categoryId) {
  const groups = (await get(`${BASE}/${categoryId}/groups`)).results || [];
  const sets = [];
  const cards = [];
  const sealed = []; // booster boxes, ETBs, packs, tins… (products with no card number or rarity)
  const prices = {};
  for (const [i, g] of groups.entries()) {
    try {
      const products = (await get(`${BASE}/${categoryId}/${g.groupId}/products`)).results || [];
      const keep = new Set();
      for (const p of products) {
        const number = ext(p, 'Number');
        const rarity = ext(p, 'Rarity');
        // Online code cards (Pokémon TCG Live and similar) aren't collectible cards: left out of sets and counts.
        if (/^code card/i.test(rarity) || /^code card\b/i.test(p.name)) continue;
        keep.add(p.productId);
        if (!number && !rarity) {
          // The barcode (UPC/EAN), when TCGplayer lists one, so the app can scan sealed products.
          const upc = String(ext(p, 'UPC') || '').replace(/\D/g, '');
          sealed.push(upc.length >= 8 ? [p.productId, p.name, g.groupId, upc] : [p.productId, p.name, g.groupId]);
        }
        else {
          const type = game === 'yugioh' ? ygoType(ext(p, 'Card Type')) : '';
          cards.push(type ? [p.productId, p.name, g.groupId, number, rarity, type] : [p.productId, p.name, g.groupId, number, rarity]);
        }
      }
      if (keep.size) {
        sets.push([g.groupId, g.name, g.abbreviation || '', (g.publishedOn || '').slice(0, 10)]);
        const rows = (await get(`${BASE}/${categoryId}/${g.groupId}/prices`)).results || [];
        for (const r of rows) {
          if (!keep.has(r.productId)) continue;
          (prices[r.productId] ||= []).push([r.subTypeName || 'Normal', money(r.marketPrice), money(r.lowPrice), money(r.midPrice)]);
        }
      }
    } catch (e) {
      console.warn(`Skipping set ${g.name}: ${e.message}`);
    }
    if (i % 25 === 0) console.log(`${game}: ${i + 1}/${groups.length} sets, ${cards.length} cards`);
  }
  return { game, sets, cards, sealed, prices };
}

const tcgcsvUpdated = (await get('https://tcgcsv.com/last-updated.txt', true)).trim();
const updated = new Date().toISOString();
const meta = { updated, tcgcsvUpdated, source: 'TCGplayer prices via tcgcsv.com', games: {} };
await mkdir(OUT, { recursive: true });

for (const [game, id] of Object.entries(GAMES)) {
  const data = await syncGame(game, id);
  const json = JSON.stringify({ ...data, updated });
  await writeFile(`${OUT}/${game}.json`, json);
  meta.games[game] = { updated, cards: data.cards.length, sealed: data.sealed.length, sets: data.sets.length, bytes: json.length };
  console.log(`${game}: ${data.cards.length} cards, ${data.sealed.length} sealed products in ${data.sets.length} sets (${(json.length / 1e6).toFixed(1)} MB)`);
}

await writeFile(`${OUT}/meta.json`, JSON.stringify(meta, null, 2));
await writeFile(`${OUT}/index.html`, `<!doctype html><meta charset="utf-8"><title>Completist prices</title><p>Completist price data. Last updated ${updated}. TCGplayer prices via tcgcsv.com.</p>`);
console.log(`Done with ${requests} requests.`);
