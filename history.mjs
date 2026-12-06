// Price history job for Card Binder.
// Runs right after sync.mjs. Keeps a growing history of TCGplayer market prices:
//   - every day for the last 35 days
//   - one point per week (Sundays) before that, back to TCGCSV's first archive (Feb 8, 2024)
// The history lives on your own GitHub Pages site. Each run reads the published copy back,
// adds the new day(s), and publishes the result, so nothing has to be committed to git.
// Only cards worth 50 cents or more get a history, which keeps the files phone-sized.

import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { existsSync, readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';

const OUT = process.argv[2] || 'public';
const SITE = (process.env.PAGES_URL || '').replace(/\/?$/, '/');
const GAMES = { pokemon: 3, onepiece: 68, magic: 1, yugioh: 2, lorcana: 71, naruto: 93 };
const RECENT_DAYS = 35;
const MIN_PRICE = 0.5;
const FIRST_DAY = '2024-02-08';
const MAX_ARCHIVES = Number(process.env.MAX_ARCHIVES || 400);
// Bump when the history starts covering new products, so older days are fetched again to fill them in.
// 2 = sealed products added. 3 = Yu-Gi-Oh!, Lorcana and Naruto added.
const HISTORY_VERSION = 3; // per run, so a long backfill can span runs
const ARCHIVE_BASE = process.env.ARCHIVE_BASE || 'https://tcgcsv.com/archive/tcgplayer/';
const UA = 'CardBinderPriceSync/1.0 (personal collection app)';
const TMP = process.env.HISTORY_TMP || '/tmp/card-binder-archive';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const dayNum = (iso) => Math.round(Date.parse(iso.slice(0, 10) + 'T00:00:00Z') / 86400000);
const isoOf = (n) => new Date(n * 86400000).toISOString().slice(0, 10);
const ymd = (n) => Number(isoOf(n).replace(/-/g, ''));
const fromYmd = (v) => dayNum(`${String(v).slice(0, 4)}-${String(v).slice(4, 6)}-${String(v).slice(6, 8)}`);
const isSunday = (n) => new Date(n * 86400000).getUTCDay() === 0;
const cents = (row) => {
  const v = typeof row.marketPrice === 'number' ? row.marketPrice : typeof row.midPrice === 'number' ? row.midPrice : null;
  return v == null || !isFinite(v) ? null : Math.round(v * 100);
};

async function get(url, kind = 'json') {
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const r = await fetch(url, { headers: { 'User-Agent': UA } });
      if (r.status === 404) return null;
      if (r.status === 429) { const e = new Error('HTTP 429'); e.throttled = true; throw e; }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return kind === 'json' ? await r.json() : Buffer.from(await r.arrayBuffer());
    } catch (e) {
      if (e.throttled || attempt === 3) throw e;
      await sleep(2000 * attempt);
    }
  }
}

// ---- 1. Today's catalog and prices (just written by sync.mjs)
const meta = JSON.parse(await readFile(`${OUT}/meta.json`, 'utf8'));
const today = dayNum(meta.tcgcsvUpdated || meta.updated);
const keepDay = (n) => today - n < RECENT_DAYS || isSunday(n);
const pidGroup = new Map(); // productId -> "game/groupId"
const live = new Map(); // productId -> [[sub, cents]]
for (const game of Object.keys(GAMES)) {
  const f = JSON.parse(await readFile(`${OUT}/${game}.json`, 'utf8'));
  for (const [pid, , groupId] of f.cards) pidGroup.set(pid, `${game}/${groupId}`);
  for (const [pid, , groupId] of f.sealed ?? []) pidGroup.set(pid, `${game}/${groupId}`);
  for (const [pid, rows] of Object.entries(f.prices)) {
    live.set(Number(pid), rows.map(([sub, market, , mid]) => [sub, cents({ marketPrice: market, midPrice: mid })]).filter((r) => r[1] != null));
  }
}

// ---- 2. Load the history already published on your site
// columns: day -> Map(productId -> Map(sub -> cents))
const columns = new Map();
const tracked = new Set();
const put = (day, pid, sub, c) => {
  if (c == null) return;
  if (!columns.has(day)) columns.set(day, new Map());
  const col = columns.get(day);
  if (!col.has(pid)) col.set(pid, new Map());
  col.get(pid).set(sub, c);
};

let index = null;
const dayVersion = new Map(); // day -> HISTORY_VERSION it was fetched with
if (SITE !== '/') {
  index = await get(`${SITE}history/index.json?t=${Date.now()}`);
} else {
  console.warn('PAGES_URL not set: starting history from scratch.');
}
if (index) {
  for (const [iso, v] of Object.entries(index.dayVersion ?? {})) dayVersion.set(dayNum(iso), v);
  console.log(`Loading ${index.files.length} published history files…`);
  const files = [...index.files];
  const workers = Array.from({ length: 8 }, async () => {
    while (files.length) {
      const key = files.shift();
      const h = await get(`${SITE}history/${key}.json?t=${Date.now()}`);
      if (!h) throw new Error(`Published history file missing: ${key}. Stopping so the existing history isn't overwritten.`);
      const days = h.dates.map(fromYmd);
      for (const [pid, subs] of Object.entries(h.s)) {
        const p = Number(pid);
        tracked.add(p);
        if (!pidGroup.has(p)) pidGroup.set(p, key);
        for (const [sub, arr] of Object.entries(subs)) arr.forEach((c, i) => put(days[i], p, sub, c));
      }
    }
  });
  await Promise.all(workers);
} else if (SITE !== '/') {
  console.log('No published history yet: this is the first run.');
}

// Cards worth tracking: anything already tracked, plus anything now worth >= 50 cents.
for (const [pid, rows] of live) if (pidGroup.has(pid) && rows.some(([, c]) => c >= MIN_PRICE * 100)) tracked.add(pid);

// ---- 3. Add today's prices from the live data
for (const [pid, rows] of live) if (tracked.has(pid)) for (const [sub, c] of rows) put(today, pid, sub, c);
dayVersion.set(today, HISTORY_VERSION);

// ---- 4. Fill in missing past days from TCGCSV's daily archives (each archive is downloaded once, ever)
const have = new Set(columns.keys());
const wanted = [];
for (let n = dayNum(FIRST_DAY); n < today; n++) if (keepDay(n) && (!have.has(n) || (dayVersion.get(n) ?? 1) < HISTORY_VERSION)) wanted.push(n);
const refills = wanted.filter((n) => have.has(n)).length;
if (refills) console.log(`${refills} day(s) will be fetched again to add newly covered products (history version ${HISTORY_VERSION}).`);
// Newest days first, so Day/Week/Month charts fill in before the older weekly points.
const batch = wanted.slice().reverse().slice(0, MAX_ARCHIVES);
console.log(`${wanted.length} archive day(s) missing, fetching ${batch.length} this run.`);
const cats = Object.values(GAMES).map(String);
let fetched = 0;
let notInArchive = 0;
let throttles = 0;
const PACE_MS = Number(process.env.ARCHIVE_PACE_MS ?? 2000); // gentle on TCGCSV's server
for (const n of batch) {
  const iso = isoOf(n);
  try {
    await sleep(PACE_MS);
    let buf;
    try {
      buf = await get(`${ARCHIVE_BASE}prices-${iso}.ppmd.7z`, 'buffer');
    } catch (e) {
      if (!e.throttled) throw e;
      throttles++;
      if (throttles >= 2) { console.warn('TCGCSV asked us to slow down again. Stopping for today; the next run continues.'); break; }
      const wait = Number(process.env.THROTTLE_WAIT_MS ?? 11 * 60 * 1000);
      console.warn(`TCGCSV asked us to slow down (HTTP 429). Waiting ${Math.round(wait / 60000)} minutes, then continuing.`);
      await sleep(wait);
      buf = await get(`${ARCHIVE_BASE}prices-${iso}.ppmd.7z`, 'buffer').catch(() => undefined);
      if (buf === undefined) { console.warn('Still throttled. Stopping for today; the next run continues.'); break; }
    }
    if (!buf) { console.warn(`No archive for ${iso}`); notInArchive++; continue; }
    await rm(TMP, { recursive: true, force: true });
    await mkdir(TMP, { recursive: true });
    await writeFile(`${TMP}/a.7z`, buf);
    execFileSync('7z', ['x', `${TMP}/a.7z`, `-o${TMP}/x`, '-y'], { stdio: 'ignore' });
    const root = existsSync(`${TMP}/x/${iso}`) ? `${TMP}/x/${iso}` : `${TMP}/x`;
    for (const cat of cats) {
      if (!existsSync(`${root}/${cat}`)) continue;
      for (const group of readdirSync(`${root}/${cat}`)) {
        const file = `${root}/${cat}/${group}/prices`;
        if (!existsSync(file)) continue;
        let data;
        try { data = JSON.parse(await readFile(file, 'utf8')); } catch { continue; }
        const rows = Array.isArray(data) ? data : data.results || [];
        for (const r of rows) if (tracked.has(r.productId)) put(n, r.productId, r.subTypeName || 'Normal', cents(r));
      }
    }
    fetched++;
    dayVersion.set(n, HISTORY_VERSION);
    if (fetched % 20 === 0) console.log(`…${fetched}/${batch.length} archives (${iso})`);
  } catch (e) {
    console.warn(`Skipping ${iso}: ${e.message}`);
  }
}
if (throttles) console.log(`Throttled ${throttles} time(s) by TCGCSV this run.`);
await rm(TMP, { recursive: true, force: true });

// ---- 5. Thin out old days (keep recent days + Sundays) and write one file per set
const days = [...columns.keys()].filter(keepDay).sort((a, b) => a - b);
const byGroup = new Map();
for (const pid of tracked) {
  const key = pidGroup.get(pid);
  if (!key) continue;
  const subs = new Set();
  for (const d of days) for (const sub of columns.get(d)?.get(pid)?.keys() ?? []) subs.add(sub);
  for (const sub of subs) {
    const arr = days.map((d) => columns.get(d)?.get(pid)?.get(sub) ?? null);
    if (arr.every((c) => c == null)) continue;
    if (!byGroup.has(key)) byGroup.set(key, {});
    ((byGroup.get(key)[pid] ||= {}))[sub] = arr;
  }
}
const dates = days.map(ymd);
let bytes = 0;
for (const [key, s] of byGroup) {
  await mkdir(`${OUT}/history/${key.split('/')[0]}`, { recursive: true });
  const json = JSON.stringify({ dates, s });
  bytes += json.length;
  await writeFile(`${OUT}/history/${key}.json`, json);
}
const files = [...byGroup.keys()].sort();
const left = wanted.length - fetched - notInArchive;
await writeFile(`${OUT}/history/index.json`, JSON.stringify({ updated: isoOf(today), days: days.map(isoOf), files, left, version: HISTORY_VERSION,
  dayVersion: Object.fromEntries(days.map((d) => [isoOf(d), dayVersion.get(d) ?? 1])) }));
console.log(`History: ${days.length} dates (${isoOf(days[0] ?? today)} to ${isoOf(today)}), ${tracked.size} cards, ${files.length} sets, ${(bytes / 1e6).toFixed(1)} MB.`);
if (left > 0) console.log(`${left} older day(s) still to fill in; the next runs will continue.`);
else console.log(`History is complete${notInArchive ? ` (${notInArchive} day(s) aren't in TCGCSV's archive)` : ''}.`);
