const UA='CardBinderPriceSync/1.0 (personal collection app)';
const r=await fetch('https://en.onepiece-cardgame.com/cardlist/',{headers:{'User-Agent':UA}}); const h=await r.text();
console.log('status',r.status,'len',h.length);
const opts=[...h.matchAll(/<option[^>]*value="(\d+)"[^>]*>([^<]*)</g)].map(m=>m[1]+' '+m[2].trim()); console.log('options',opts.length, opts.slice(0,8).join(' | '));
const i=h.indexOf('cardlist/card/'); console.log('IMGCTX', h.slice(Math.max(0,i-1500), i+300).replace(/\s+/g,' '));
const ser=opts[0]?.split(' ')[0]; if(ser){const r2=await fetch('https://en.onepiece-cardgame.com/cardlist/?series='+ser,{headers:{'User-Agent':UA}}); const h2=await r2.text(); console.log('series',ser,'len',h2.length,'imgs',(h2.match(/cardlist\/card\/[A-Z0-9_-]+\.png/g)||[]).length); const j=h2.indexOf('cardlist/card/'); console.log('SERCTX',h2.slice(Math.max(0,j-1200),j+200).replace(/\s+/g,' '));}
