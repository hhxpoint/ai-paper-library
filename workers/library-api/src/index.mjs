import {
  LexIndex, MetaArrays, VecIndex, CoarseIndex,
  hybridSearch,
} from './hybrid-core.mjs';

const ALLOWED_ORIGINS = new Set([
  'https://hhxpoint.github.io',
  'http://localhost:4321', 'http://127.0.0.1:4321',
  'http://localhost:4322', 'http://127.0.0.1:4322',
  'http://localhost:4173', 'http://127.0.0.1:4173',
  'http://localhost:8080', 'http://127.0.0.1:8080',
]);

let bundlePromise = null;
let pcawCache = null;
const ctxShardCache = new Map();
const qvecCache = new Map();
const searchResultCache = new Map();
const askResultCache = new Map();

function lruMapSet(map, key, val, max) {
  if (map.has(key)) map.delete(key);
  map.set(key, val);
  while (map.size > max) map.delete(map.keys().next().value);
}
const rateMap = new Map();

function corsHeaders(origin) {
  const h = {
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Max-Age': '86400',
    'Vary': 'Origin',
  };
  if (origin && ALLOWED_ORIGINS.has(origin)) h['Access-Control-Allow-Origin'] = origin;
  return h;
}

function jsonResponse(obj, status, origin, extraHeaders = {}) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      ...corsHeaders(origin),
      ...extraHeaders,
    },
  });
}

function checkRate(ip, bucket, limit, windowMs) {
  const now = Date.now();
  const key = `${bucket}:${ip}`;
  let arr = rateMap.get(key) || [];
  arr = arr.filter((t) => now - t < windowMs);
  if (arr.length >= limit) {
    rateMap.set(key, arr);
    return false;
  }
  arr.push(now);
  rateMap.set(key, arr);
  if (rateMap.size > 5000) {
    for (const k of rateMap.keys()) {
      rateMap.delete(k);
      if (rateMap.size <= 2500) break;
    }
  }
  return true;
}

async function sha256Hex(str) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(str));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

function indexBaseUrls(env) {
  const repo = env.INDEX_REPO || 'hhxpoint/ai-paper-library';
  const ref = env.INDEX_REF || 'main';
  return [
    `https://cdn.jsdelivr.net/gh/${repo}@${ref}/data/index`,
    `https://fastly.jsdelivr.net/gh/${repo}@${ref}/data/index`,
    `https://raw.githubusercontent.com/${repo}/${ref}/data/index`,
  ];
}

async function fetchCdnBytes(env, relPath) {
  const bases = indexBaseUrls(env);
  let lastErr = null;
  for (const base of bases) {
    const url = `${base}/${relPath}`;
    try {
      const resp = await fetch(url, { cf: { cacheEverything: true, cacheTtl: 86400 } });
      if (!resp.ok) { lastErr = new Error(`HTTP ${resp.status} for ${url}`); continue; }
      const buf = await resp.arrayBuffer();
      if (!buf || buf.byteLength === 0) { lastErr = new Error(`empty body for ${url}`); continue; }
      return buf;
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error(`failed to fetch ${relPath}`);
}

async function fetchGzBuffer(env, fileName) {
  const bytes = await fetchCdnBytes(env, fileName);
  const u8 = new Uint8Array(bytes);
  if (u8.length < 2 || u8[0] !== 0x1f || u8[1] !== 0x8b) return bytes;
  const ds = new DecompressionStream('gzip');
  const stream = new Response(bytes).body.pipeThrough(ds);
  return await new Response(stream).arrayBuffer();
}

async function loadBundle(env) {
  if (!bundlePromise) {
    bundlePromise = (async () => {
      const manifestBytes = await fetchCdnBytes(env, 'manifest.json');
      const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
      const [lexB, metaB, tagsB, coarseB, cvecB, conceptsBuf, ...vecBs] = await Promise.all([
        fetchGzBuffer(env, manifest.files.lex[0].file),
        fetchGzBuffer(env, manifest.files.meta.file),
        fetchGzBuffer(env, manifest.files.tags.file),
        fetchGzBuffer(env, manifest.files.coarse.file),
        fetchGzBuffer(env, manifest.files.cvec[0].file),
        fetchCdnBytes(env, manifest.files.concepts.file),
        ...manifest.files.vec.map((v) => fetchGzBuffer(env, v.file)),
      ]);
      const lex = new LexIndex(lexB);
      const meta = new MetaArrays(metaB);
      const tags = new Uint8Array(tagsB);
      const coarse = new CoarseIndex(coarseB);
      const cvecI8 = new Int8Array(cvecB);
      const concepts = JSON.parse(new TextDecoder().decode(conceptsBuf));
      const vec = new VecIndex(manifest.files.vec.map((v, i) => ({ start: v.start, count: v.count, buf: vecBs[i] })), manifest.dims);
      const bundle = { manifest, lex, meta, tags, coarse, vec, cvecI8, concepts };
      return bundle;
    })().catch((err) => {
      bundlePromise = null;
      throw err;
    });
  }
  return bundlePromise;
}

async function loadPcaw(env) {
  if (pcawCache) return pcawCache;
  const buf = await fetchCdnBytes(env, 'pcaw.bin');
  const mu = new Float32Array(buf, 16, 1024);
  const W = new Float32Array(buf, 16 + 4096, 1024 * 128);
  pcawCache = { mu, W };
  return pcawCache;
}

function projectTo128(vec1024, mu, W) {
  const y = new Float32Array(128);
  for (let i = 0; i < 1024; i++) {
    const xi = vec1024[i] - mu[i];
    if (xi === 0) continue;
    const base = i * 128;
    for (let j = 0; j < 128; j++) y[j] += xi * W[base + j];
  }
  let norm = 0;
  for (let j = 0; j < 128; j++) norm += y[j] * y[j];
  norm = Math.sqrt(norm) || 1;
  for (let j = 0; j < 128; j++) y[j] /= norm;
  return y;
}

async function embedQuery1024(env, text, ctx) {
  const clean = (text || '').trim().slice(0, 1200);
  if (!clean) return null;
  const cached = qvecCache.get(clean);
  if (cached) return cached;
  let res = null;
  let lastAiErr = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      res = await env.AI.run('@cf/baai/bge-m3', { text: [clean] });
      if (res) break;
    } catch (e) {
      lastAiErr = e;
    }
  }
  if (!res) throw lastAiErr || new Error('bge-m3 failed');
  let vec = null;
  if (res && Array.isArray(res.data) && Array.isArray(res.data[0])) vec = res.data[0];
  else if (res && Array.isArray(res.data) && res.data.length === 1024) vec = res.data;
  else if (res && Array.isArray(res.result?.data) && Array.isArray(res.result.data[0])) vec = res.result.data[0];
  if (!vec || vec.length !== 1024) return null;
  const f32 = new Float32Array(vec);
  // L2 normalize 1024d vector before PCA projection.
  let n2 = 0;
  for (let i = 0; i < 1024; i++) n2 += f32[i] * f32[i];
  n2 = Math.sqrt(n2) || 1;
  for (let i = 0; i < 1024; i++) f32[i] /= n2;
  if (qvecCache.size >= 64) qvecCache.delete(qvecCache.keys().next().value);
  qvecCache.set(clean, f32);
  return f32;
}

function enrichHits(res, bundle, limit) {
  const { meta, manifest } = bundle;
  const out = [];
  const n = Math.min(limit, res.hits.length);
  for (let k = 0; k < n; k++) {
    const h = res.hits[k];
    const i = h.i;
    out.push({
      i,
      shardIdx: meta.sidx[i],
      row: meta.row[i],
      s: h.s,
      cit: h.cit,
      year: h.year,
      kind: h.kind,
    });
  }
  return out;
}

const cardCache = new Map();
let compactBlogsPromise = null;

async function fetchDataBytes(env, dataRel) {
  let lastErr = null;
  for (const base of dataBaseUrls(env)) {
    const url = `${base}/${dataRel}`;
    try {
      const resp = await fetch(url, { cf: { cacheEverything: true, cacheTtl: 86400 } });
      if (!resp.ok) { lastErr = new Error(`HTTP ${resp.status} ${url}`); continue; }
      const buf = await resp.arrayBuffer();
      if (!buf || buf.byteLength === 0) { lastErr = new Error(`empty ${url}`); continue; }
      return buf;
    } catch (e) { lastErr = e; }
  }
  throw lastErr || new Error(`fetch failed ${dataRel}`);
}

function loadCompactBlogs(env) {
  if (!compactBlogsPromise) {
    compactBlogsPromise = fetchDataBytes(env, 'blogs.json')
      .then((buf) => {
        const j = JSON.parse(new TextDecoder().decode(buf));
        const list = Array.isArray(j.blogs) ? j.blogs : [];
        const out = new Array(list.length);
        for (let i = 0; i < list.length; i++) {
          const b = list[i] || {};
          out[i] = {
            t: b.t || '',
            d: b.d || '',
            y: b.y || (b.d ? Number(String(b.d).slice(0, 4)) || 0 : 0),
            ab: String(b.ab || '').slice(0, 200),
            ax: b.ax || null,
            url: b.url || '',
            lab: b.lab || b.src || '',
            f: Array.isArray(b.f) ? b.f : [],
            kind: b.kind === 'report' ? 2 : 1,
            i: b.i || '',
          };
        }
        return out;
      })
      .catch((e) => { compactBlogsPromise = null; throw e; });
  }
  return compactBlogsPromise;
}

async function hydrateSearchCards(env, bundle, sliceHits) {
  const { manifest, tags } = bundle;
  const missingPaperShards = new Map();
  const needBlogs = new Set();
  for (const h of sliceHits) {
    if (cardCache.has(`${manifest.builtAt}:${h.i}:${h.kind}`)) continue;
    const sh = manifest.shards[h.shardIdx] || {};
    if (h.kind === 0 && sh.v !== 'blogs') {
      const key = `${sh.v}/${sh.y}`;
      if (!missingPaperShards.has(key)) missingPaperShards.set(key, { v: sh.v, y: sh.y, rows: new Set() });
      missingPaperShards.get(key).rows.add(h.row);
    } else {
      needBlogs.add(1);
    }
  }
  const shardObjs = new Map();
  await Promise.all([...missingPaperShards.entries()].map(async ([key, info]) => {
    try {
      const buf = await fetchDataBytes(env, `shards/${key}.json`);
      const parsed = JSON.parse(new TextDecoder().decode(buf));
      const slim = new Map();
      for (const r of info.rows) {
        const p = parsed && parsed.papers ? parsed.papers[r] : null;
        if (p) slim.set(r, p);
      }
      shardObjs.set(key, slim);
    } catch {
      shardObjs.set(key, new Map());
    }
  }));
  let blogsArr = null;
  if (needBlogs.size) blogsArr = await loadCompactBlogs(env).catch(() => []);

  const leafIdsFor = (docIdx) => {
    const out = [];
    for (let k = 0; k < 4; k++) {
      const t = tags[docIdx * 4 + k];
      if (t !== 255 && manifest.leaves[t]) out.push(manifest.leaves[t].id);
    }
    return out;
  };

  const out = [];
  for (const h of sliceHits) {
    const ck = `${manifest.builtAt}:${h.i}:${h.kind}`;
    const cached = cardCache.get(ck);
    if (cached) { out.push({ ...cached, s: h.s }); continue; }
    const si = h.shardIdx;
    const row = h.row;
    const sh = manifest.shards[si] || { v: '', y: 0 };
    const v = h.kind === 0 ? (sh.v || '') : '';
    const yr = h.year || sh.y || 0;
    let card = null;
    if (h.kind === 0 && sh.v !== 'blogs') {
      const slim = shardObjs.get(`${sh.v}/${sh.y}`);
      const p = slim ? slim.get(row) : null;
      const t = p ? p.t : '';
      if (!t) { out.push(null); continue; }
      card = {
        docIdx: h.i, shardIdx: si, row, kind: 0,
        i: p.i || `paper-${h.i}`,
        t,
        a: p.a || '',
        y: sh.y || yr, year: sh.y || yr,
        v, abbr: v.toUpperCase(), ccf: '',
        p: p.p || '', tr: p.tr || '',
        aw: Array.isArray(p.aw) ? p.aw : [],
        pdf: p.pdf || '', url: p.url || '',
        ax: p.ax || null,
        c: typeof p.c === 'number' ? p.c : (typeof h.cit === 'number' && h.cit < 0xffffffff ? h.cit : null),
        f: Array.isArray(p.f) && p.f.length ? p.f : leafIdsFor(h.i),
        s: h.s, abSnippet: '', lab: '', date: String(sh.y || yr || ''),
      };
    } else {
      const b = blogsArr && blogsArr[row];
      if (!b) { out.push(null); continue; }
      const bKind = h.kind === 2 ? 2 : (b.kind || 1);
      card = {
        docIdx: h.i, shardIdx: si, row, kind: bKind,
        i: b.i || `blog-${h.i}`,
        t: b.t || '',
        a: '',
        y: yr || b.y, year: yr || b.y,
        v: '', abbr: b.lab || 'Lab', ccf: '',
        p: bKind === 2 ? '技术报告' : '技术博客',
        tr: '', aw: [], pdf: '', url: b.url || '',
        ax: b.ax || null, c: null,
        f: b.f && b.f.length ? b.f : leafIdsFor(h.i),
        s: h.s, abSnippet: b.ab || '', lab: b.lab || '', date: b.d || '',
      };
    }
    lruMapSet(cardCache, ck, card, 600);
    out.push({ ...card });
  }
  return out;
}

async function handleSearch(request, env, ctx, origin) {
  const t0 = Date.now();
  let body;
  try { body = await request.json(); } catch { return jsonResponse({ error: 'invalid JSON body' }, 400, origin); }
  const q = typeof body.q === 'string' ? body.q.slice(0, 500) : '';
  const filters = body.filters && typeof body.filters === 'object' ? body.filters : {};
  const topK = Math.min(300, Math.max(10, Number(body.topK) || 120));
  const cardLimit = Math.min(24, Math.max(0, Number(body.hydrateCount) || 0));

  const bundle = await loadBundle(env);
  const reqCacheKey = JSON.stringify({ q, filters, topK, cardLimit, builtAt: bundle.manifest.builtAt });
  const cache = caches.default;
  const ck = new Request('https://biblio-internal.cache/search5/' + (await sha256Hex(reqCacheKey)));
  const hit = await cache.match(ck);
  if (hit) {
    const j = await hit.json();
    j.cached = true;
    return jsonResponse(j, 200, origin);
  }
  const cached = searchResultCache.get(reqCacheKey);
  if (cached) {
    return jsonResponse({ ...cached, cached: true }, 200, origin);
  }

  const embedText = (q || '').trim() || '';
  let qVec128 = null;
  let embedMs = 0;
  let embedError = null;
  if (embedText) {
    const te = Date.now();
    const q1024 = await embedQuery1024(env, embedText, ctx).catch((e) => { embedError = String(e?.message || e).slice(0, 140); return null; });
    embedMs = Date.now() - te;
    if (q1024) {
      const { mu, W } = await loadPcaw(env);
      qVec128 = projectTo128(q1024, mu, W);
    }
  }

  const tr = Date.now();
  const res = hybridSearch(bundle, q, filters, {
    queryVec128: qVec128,
    concepts: bundle.concepts,
    cvec: bundle.cvecI8,
    topK,
    candidateK: 1500,
    useCoarse: true,
    numClusters: 44,
  });
  const searchMs = Date.now() - tr;

  const enrichedHits = enrichHits(res, bundle, topK);
  let cards = [];
  let cardsError = null;
  if (cardLimit > 0 && enrichedHits.length) {
    cards = await hydrateSearchCards(env, bundle, enrichedHits.slice(0, cardLimit)).catch((e) => {
      cardsError = String(e?.message || e).slice(0, 160);
      return [];
    });
  }
  const out = {
    mode: 'cloud',
    q,
    tookMs: Date.now() - t0,
    embedMs,
    embedError,
    searchMs,
    builtAt: bundle.manifest.builtAt,
    count: res.hits.length,
    intent: res.meta,
    hits: enrichedHits,
    cards,
    cardsError,
    cached: false,
  };
  lruMapSet(searchResultCache, reqCacheKey, out, 40);
  ctx.waitUntil(cache.put(ck, new Response(JSON.stringify(out), { headers: { 'Content-Type': 'application/json', 'Cache-Control': 'public, max-age=21600' } })).catch(() => {}));
  return jsonResponse(out, 200, origin);
}

const SYS_PROMPT = [
  '你是一位严谨的人工智能领域研究综述助手。',
  '你只能依据用户消息里给出的编号文献材料（每条以 [#k] 标记）撰写中文综述，不得编造文献、数据、结论或任何外部事实。',
  '写作要求：',
  '1. 输出 3 段紧凑中文（总计约 350 至 500 字），分别概括：主要研究问题与方法路线、代表性工作之间的具体差异或互补关系、当前趋势与尚未解决的问题。',
  '2. 每一处具体工作陈述后必须紧跟引用编号，格式严格为 [#1] 或 [#1][#3]（只使用材料里真实出现的编号，不要写成 [1]，不要写 #1, #2 合写）。',
  '3. 严禁输出任何网址、DOI 或 arXiv 编号链接，严禁输出编号列表本身，只写综述正文。',
].join('\n');

function cleanAnswerText(text, maxRef) {
  let t = String(text || '').replace(/```[\s\S]*?```/g, (m) => m.replace(/```[a-z]*/gi, '').replace(/```/g, ''));
  t = t.replace(/https?:\/\/[^\s)\]，。；]+/g, '');
  t = t.replace(/\[#(\d+)\]/g, (m, numStr) => {
    const n = parseInt(numStr, 10);
    return (n >= 1 && n <= maxRef) ? m : '';
  });
  // Convert accidental [1] style numeric citations to [#1] when in range.
  t = t.replace(/(?<!\[)\[(\d{1,2})\](?!\])/g, (m, numStr) => {
    const n = parseInt(numStr, 10);
    return (n >= 1 && n <= maxRef) ? `[#${n}]` : '';
  });
  t = t.replace(/[ \t]{2,}/g, ' ').trim();
  return t;
}

function extractUsedRefs(text, maxRef) {
  const used = new Set();
  const re = /\[#(\d+)\]/g;
  for (const m of text.matchAll(re)) {
    const n = parseInt(m[1], 10);
    if (n >= 1 && n <= maxRef) used.add(n);
  }
  return [...used].sort((a, b) => a - b);
}

async function loadShardCtx(env, sidx) {
  if (ctxShardCache.has(sidx)) return ctxShardCache.get(sidx);
  const buf = await fetchCdnBytes(env, `ctx/${sidx}.json`).catch(() => null);
  if (!buf) return [];
  const arr = JSON.parse(new TextDecoder().decode(buf));
  if (ctxShardCache.size > 14) {
    const firstKey = ctxShardCache.keys().next().value;
    ctxShardCache.delete(firstKey);
  }
  ctxShardCache.set(sidx, arr);
  return arr;
}

function computeDigest(contexts, bundle, nowYear) {
  const { manifest, meta, tags } = bundle;
  const leafCounts = new Map();
  const groupCounts = new Map();
  const venueCounts = new Map();
  for (const c of contexts) {
    const i = c.docIdx;
    const lid = tags[i * 4];
    if (lid !== 255) {
      leafCounts.set(lid, (leafCounts.get(lid) || 0) + 1);
      const gIdx = manifest.leafGroupIdx[lid];
      groupCounts.set(gIdx, (groupCounts.get(gIdx) || 0) + 1);
    }
    if (meta.kind[i] === 0) {
      const vid = meta.vidx[i];
      const vname = manifest.shards[meta.sidx[i]]?.v || '';
      venueCounts.set(vname, (venueCounts.get(vname) || 0) + 1);
    }
  }
  const leafTop = [...leafCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5)
    .map(([lid, n]) => ({ id: manifest.leaves[lid].id, zh: manifest.leaves[lid].zh, n }));
  const groupTop = [...groupCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4)
    .map(([gIdx, n]) => ({ id: manifest.groups[gIdx].id, zh: manifest.groups[gIdx].zh, n }));
  const venueTop = [...venueCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5)
    .map(([v, n]) => ({ v, n }));

  const cited = contexts.filter((c) => c.cit !== null).sort((a, b) => b.cit - a.cit);
  const topCited = cited.slice(0, 5).map((c) => ({ ref: c.ref, title: c.title, cit: c.cit, year: c.year, id: c.id }));
  const years = contexts.map((c) => c.year).filter((y) => y > 0);
  return { groupTop, leafTop, venueTop, topCited, yearMin: years.length ? Math.min(...years) : 0, yearMax: years.length ? Math.max(...years) : 0 };
}

async function handleAsk(request, env, ctx, origin) {
  const t0 = Date.now();
  let body;
  try { body = await request.json(); } catch { return jsonResponse({ error: 'invalid JSON body' }, 400, origin); }
  const q = typeof body.q === 'string' ? body.q.trim().slice(0, 500) : '';
  if (!q) return jsonResponse({ error: 'empty q' }, 400, origin);
  const filters = body.filters && typeof body.filters === 'object' ? body.filters : {};

  const bundle = await loadBundle(env);
  const reqCacheKey = JSON.stringify({ q, filters, builtAt: bundle.manifest.builtAt });
  const cache = caches.default;
  const ck = new Request('https://biblio-internal.cache/ask4/' + (await sha256Hex(reqCacheKey)));
  const hit = await cache.match(ck);
  if (hit) {
    const j = await hit.json();
    j.cached = true;
    return jsonResponse(j, 200, origin);
  }
  const cached = askResultCache.get(reqCacheKey);
  if (cached) {
    return jsonResponse({ ...cached, cached: true }, 200, origin);
  }

  let embedError = null;
  const q1024 = await embedQuery1024(env, q, ctx).catch((e) => { embedError = String(e?.message || e).slice(0, 140); return null; });
  let qVec128 = null;
  if (q1024) {
    const { mu, W } = await loadPcaw(env);
    qVec128 = projectTo128(q1024, mu, W);
  }
  const res = hybridSearch(bundle, q, filters, {
    queryVec128: qVec128,
    concepts: bundle.concepts,
    cvec: bundle.cvecI8,
    topK: 40,
    candidateK: 1500,
    useCoarse: true,
    numClusters: 44,
  });

  const { meta, manifest } = bundle;
  const topDocs = res.hits.slice(0, 48);
  const sidxSet = new Set();
  const chosen = [];
  for (const h of topDocs) {
    const si = meta.sidx[h.i];
    if (!sidxSet.has(si) && sidxSet.size >= 8) continue;
    sidxSet.add(si);
    chosen.push(h);
    if (chosen.length >= 16) break;
  }
  const ctxMap = new Map();
  await Promise.all([...sidxSet].map(async (si) => {
    ctxMap.set(si, await loadShardCtx(env, si));
  }));
  const orderedTop = chosen;

  const contexts = [];
  for (let k = 0; k < orderedTop.length; k++) {
    const h = orderedTop[k];
    const si = meta.sidx[h.i];
    const r = meta.row[h.i];
    const arr = ctxMap.get(si) || [];
    const rec = arr[r];
    if (!rec) continue;
    const isPaper = h.kind === 0;
    const venue = isPaper ? (manifest.shards[si]?.v || '') : (rec[6] || 'Lab');
    contexts.push({
      ref: contexts.length + 1,
      docIdx: h.i,
      i: h.i,
      id: rec[3] || null,
      title: rec[0] || '',
      year: rec[1] || h.year,
      snippet: rec[2] || '',
      ax: rec[4] || null,
      url: rec[5] || null,
      venue,
      kind: h.kind,
      shardIdx: si,
      row: r,
      cit: meta.cit[h.i] === 0xffffffff ? null : meta.cit[h.i],
    });
  }
  const digest = computeDigest(contexts, bundle, new Date().getUTCFullYear());

  if (contexts.length === 0) {
    return jsonResponse({ mode: 'retrieve', answer: null, citations: [], usedRefs: [], digest, error: 'no_context', tookMs: Date.now() - t0 }, 200, origin);
  }

  const ctxLines = contexts.map((c) => {
    const kindLabel = c.kind === 0 ? `${c.venue.toUpperCase()} ${c.year}` : `${c.venue} ${c.kind === 2 ? '技术报告' : '技术博客'} ${c.year || ''}`;
    const citLabel = c.cit !== null ? ` 被引${c.cit}` : '';
    return `[#${c.ref}] 标题：${c.title} | 来源：${kindLabel}${citLabel} | 摘要要点：${c.snippet || '（无摘要片段）'}`;
  }).join('\n');

  const userPrompt = `用户问题：${q}\n\n检索到的文献材料（共 ${contexts.length} 条，按相关度排序）：\n${ctxLines}\n\n请严格按系统提示的格式撰写综述，所有论断标注 [#k]。`;
  let answer = null;
  let llmError = null;
  try {
    const aiRes = await Promise.race([
      env.AI.run('@cf/meta/llama-3.3-70b-instruct-fp8-fast', {
        messages: [
          { role: 'system', content: SYS_PROMPT },
          { role: 'user', content: userPrompt },
        ],
        max_tokens: 700,
        temperature: 0.2,
      }),
      new Promise((_, reject) => setTimeout(() => reject(new Error('llm_timeout')), 22000)),
    ]);
    const raw = aiRes?.response || aiRes?.choices?.[0]?.message?.content || '';
    const cleaned = cleanAnswerText(raw, contexts.length);
    if (cleaned.length >= 40) answer = cleaned;
    else llmError = 'empty_response';
  } catch (e) {
    llmError = String(e?.message || e).slice(0, 120);
  }

  const usedRefs = answer ? extractUsedRefs(answer, contexts.length) : [];
  const out = {
    mode: answer ? 'rag' : 'retrieve',
    answer,
    digest,
    citations: contexts,
    usedRefs: usedRefs.length ? usedRefs : (answer ? [] : contexts.slice(0, 10).map((c) => c.ref)),
    llmError,
    embedError,
    qVecSource: res.meta?.qVecSource || null,
    q,
    tookMs: Date.now() - t0,
    builtAt: bundle.manifest.builtAt,
    cached: false,
  };
  if (answer) {
    lruMapSet(askResultCache, reqCacheKey, out, 24);
    ctx.waitUntil(cache.put(ck, new Response(JSON.stringify(out), { headers: { 'Content-Type': 'application/json', 'Cache-Control': 'public, max-age=604800' } })).catch(() => {}));
  }
  return jsonResponse(out, 200, origin);
}


function dataBaseUrls(env) {
  const repo = env.INDEX_REPO || 'hhxpoint/ai-paper-library';
  const ref = env.INDEX_REF || 'main';
  return [
    `https://cdn.jsdelivr.net/gh/${repo}@${ref}/data`,
    `https://fastly.jsdelivr.net/gh/${repo}@${ref}/data`,
    `https://raw.githubusercontent.com/${repo}/${ref}/data`,
  ];
}

async function handleStaticData(reqPath, origin, env) {
  let sub = null;
  let ctype = 'application/octet-stream';
  if (reqPath.startsWith('/index/')) {
    const rel = reqPath.slice('/index/'.length);
    if (!/^(?:manifest\.json|concepts\.json|pcaw\.bin|[a-z]+-\d+\.bin(?:\.gz)?|ctx\/\d+\.json)$/.test(rel)) return null;
    sub = `index/${rel}`;
    if (rel.endsWith('.json')) ctype = 'application/json; charset=utf-8';
  } else if (reqPath.startsWith('/shard/')) {
    const rest = reqPath.slice('/shard/'.length);
    const m = rest.match(/^([a-z0-9-]{2,20})\/(\d{4}(?:\.abs)?\.json)$/);
    if (!m || m[1] === 'blogs') return null;
    sub = `shards/${m[1]}/${m[2]}`;
    ctype = 'application/json; charset=utf-8';
  } else if (reqPath === '/file/blogs.json') {
    sub = 'blogs.json';
    ctype = 'application/json; charset=utf-8';
  } else {
    return null;
  }
  for (const base of dataBaseUrls(env)) {
    const u = `${base}/${sub}`;
    try {
      const resp = await fetch(u, { cf: { cacheEverything: true, cacheTtl: 86400 } });
      if (!resp.ok) continue;
      return new Response(resp.body, {
        status: 200,
        headers: {
          ...corsHeaders(origin),
          'Content-Type': ctype,
          'Cache-Control': 'public, max-age=86400',
        },
      });
    } catch {
      // try next upstream mirror
    }
  }
  return jsonResponse({ error: 'upstream unavailable' }, 502, origin, { 'Cache-Control': 'no-store' });
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const origin = request.headers.get('Origin') || '';
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: corsHeaders(origin) });
    }
    if (origin && !ALLOWED_ORIGINS.has(origin)) {
      return jsonResponse({ error: 'origin not allowed' }, 403, origin);
    }
    const ip = request.headers.get('CF-Connecting-IP') || 'unknown';

    try {
      if (request.method === 'GET' && (url.pathname.startsWith('/index/') || url.pathname.startsWith('/shard/') || url.pathname === '/file/blogs.json')) {
        if (!checkRate(ip, 'f', 360, 60000)) return jsonResponse({ error: 'rate limited' }, 429, origin);
        const r = await handleStaticData(url.pathname, origin, env);
        if (r) return r;
        return jsonResponse({ error: 'invalid path' }, 400, origin);
      }
      if (url.pathname === '/health' && request.method === 'GET') {
        return jsonResponse({ ok: true, service: 'bibliotheca-api', ts: new Date().toISOString(), indexRef: env.INDEX_REF }, 200, origin, { 'Cache-Control': 'no-store' });
      }
      if (url.pathname === '/manifest' && request.method === 'GET') {
        const bundle = await loadBundle(env);
        return jsonResponse({ manifest: bundle.manifest }, 200, origin, { 'Cache-Control': 'public, max-age=3600' });
      }
      if (url.pathname === '/search' && request.method === 'POST') {
        if (!checkRate(ip, 's', 60, 60000)) return jsonResponse({ error: 'rate limited' }, 429, origin);
        return await handleSearch(request, env, ctx, origin);
      }
      if (url.pathname === '/ask' && request.method === 'POST') {
        if (!checkRate(ip, 'a', 20, 60000)) return jsonResponse({ error: 'rate limited' }, 429, origin);
        return await handleAsk(request, env, ctx, origin);
      }
      return jsonResponse({ error: 'not found' }, 404, origin);
    } catch (e) {
      return jsonResponse({ error: String(e?.message || e).slice(0, 200), mode: 'error' }, 502, origin);
    }
  },
};
