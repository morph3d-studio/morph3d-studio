'use strict';

require('dotenv').config();
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const express = require('express');
const cors = require('cors');

const app = express();
const PORT = Number(process.env.PORT) || 3000;
app.set('trust proxy', 1);

app.use(cors({
  origin: process.env.ALLOWED_ORIGIN || '*',
  methods: ['GET', 'POST', 'OPTIONS'],
}));
app.use(express.json({ limit: '15mb' }));

// Serve /public first, with automatic fallback if index.html is in repo root
const publicDir = path.join(__dirname, 'public');
if (fs.existsSync(publicDir)) app.use(express.static(publicDir));

app.get('/', (_req, res) => {
  const pubIndex = path.join(publicDir, 'index.html');
  const rootIndex = path.join(__dirname, 'index.html');
  if (fs.existsSync(pubIndex)) return res.sendFile(pubIndex);
  if (fs.existsSync(rootIndex)) return res.sendFile(rootIndex);
  res.status(404).send('index.html not found in /public or root folder.');
});

// Rate Limiter with automatic cleanup
const rateMap = new Map();
const WINDOW_MS = 10 * 60 * 1000;
const MAX_REQS = 12;

setInterval(() => {
  const now = Date.now();
  for (const [k, v] of rateMap.entries()) {
    if (now > v.resetAt) rateMap.delete(k);
  }
}, 5 * 60 * 1000).unref();

function rateLimit(req, res, next) {
  const ip = req.ip || req.socket.remoteAddress || 'unknown';
  const now = Date.now();
  const entry = rateMap.get(ip) || { count: 0, resetAt: now + WINDOW_MS };
  if (now > entry.resetAt) {
    entry.count = 0;
    entry.resetAt = now + WINDOW_MS;
  }
  entry.count += 1;
  rateMap.set(ip, entry);
  if (entry.count > MAX_REQS) {
    return res.status(429).json({ error: 'Rate limit exceeded. Please wait a few minutes and try again.' });
  }
  next();
}

// Async Job Store (stores remoteGlbUrl server-side for Zero-SSRF streaming)
const jobs = new Map();
const JOB_TTL_MS = 30 * 60 * 1000;
const MAX_GLB_BYTES = 65 * 1024 * 1024;

setInterval(() => {
  const now = Date.now();
  for (const [id, job] of jobs.entries()) {
    if (now - job.updatedAt > JOB_TTL_MS) jobs.delete(id);
  }
}, 5 * 60 * 1000).unref();

function updateJob(jobId, patch) {
  const existing = jobs.get(jobId);
  if (!existing) return;
  Object.assign(existing, patch, { updatedAt: Date.now() });
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 45000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function dataUriToBuffer(dataUri) {
  const match = /^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/.exec(dataUri || '');
  if (!match) throw new Error('Invalid image_data_uri format. Expected base64 data:image/... URI.');
  return { mime: match[1], buffer: Buffer.from(match[2], 'base64') };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ==================================================
// GRADIO QUEUE SESSION HELPER (Fixes TRELLIS Error: null!)
// ==================================================
async function runGradioQueueStep(base, fnIndex, data, sessionHash, authHeaders, onStatus) {
  const joinRes = await fetchWithTimeout(`${base}/gradio_api/queue/join`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders },
    body: JSON.stringify({ data, fn_index: fnIndex, session_hash: sessionHash }),
  }, 30000);
  if (!joinRes.ok) {
    throw new Error(`Gradio queue join failed (${joinRes.status})`);
  }
  const { event_id: eventId } = await joinRes.json();

  const streamRes = await fetchWithTimeout(
    `${base}/gradio_api/queue/data?session_hash=${encodeURIComponent(sessionHash)}`,
    { headers: authHeaders },
    300000
  );
  if (!streamRes.ok) {
    throw new Error(`Gradio queue stream failed (${streamRes.status})`);
  }

  const reader = streamRes.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });

    let idx;
    while ((idx = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (!line.startsWith('data:')) continue;
      let msg;
      try { msg = JSON.parse(line.slice(5).trim()); } catch (_) { continue; }
      if (eventId && msg.event_id && msg.event_id !== eventId) continue;

      if (msg.msg === 'estimation' && onStatus) {
        onStatus(35, `In Free GPU queue (pos ${msg.rank ?? 0})...`);
      } else if (msg.msg === 'process_starts' && onStatus) {
        onStatus(55, 'Generating 360° 3D mesh on Free GPU...');
      } else if (msg.msg === 'progress' && onStatus && Array.isArray(msg.progress_data) && msg.progress_data[0]) {
        const pd = msg.progress_data[0];
        if (pd.index != null && pd.length) {
          const pct = Math.min(92, 55 + Math.round((pd.index / pd.length) * 35));
          onStatus(pct, pd.desc || 'Building 3D geometry & texture...');
        }
      } else if (msg.msg === 'process_completed') {
        try { reader.cancel(); } catch (_) {}
        if (msg.success === false) {
          const rawErr = msg.output?.error || msg.title || '';
          const cleanErr = rawErr && rawErr !== 'null'
            ? String(rawErr)
            : 'Free Hugging Face ZeroGPU quota busy — wait a minute or add a free HF_TOKEN in Render Environment.';
          throw new Error(cleanErr);
        }
        return msg.output?.data || [];
      }
    }
  }
  throw new Error('Free GPU stream ended before returning a 3D model.');
}

async function getSpaceFnIds(base, apiNames, authHeaders) {
  const res = await fetchWithTimeout(`${base}/config`, { headers: authHeaders }, 20000);
  if (!res.ok) throw new Error(`Could not load Space config (${res.status})`);
  const cfg = await res.json();
  const ids = {};
  for (const dep of cfg.dependencies || []) {
    if (apiNames.includes(dep.api_name)) {
      ids[dep.api_name] = dep.id;
    }
  }
  return ids;
}

async function uploadToGradio(base, imageDataUri, authHeaders) {
  const { buffer, mime } = dataUriToBuffer(imageDataUri);
  const ext = mime === 'image/jpeg' ? 'jpg' : (mime === 'image/webp' ? 'webp' : 'png');
  const fname = `input.${ext}`;
  const fd = new FormData();
  fd.append('files', new Blob([buffer], { type: mime }), fname);
  const upRes = await fetchWithTimeout(`${base}/gradio_api/upload`, {
    method: 'POST', headers: authHeaders, body: fd,
  }, 30000);
  if (!upRes.ok) throw new Error(`Upload failed (${upRes.status})`);
  const upJson = await upRes.json();
  const uploadedPath = Array.isArray(upJson) ? upJson[0] : upJson.path;
  if (!uploadedPath) throw new Error('Space did not return an uploaded file path.');
  return { path: uploadedPath, meta: { _type: 'gradio.FileData' }, orig_name: fname };
}

function extractGlbUrl(base, dataArr) {
  for (const item of dataArr || []) {
    if (!item) continue;
    const candidate = typeof item === 'string' ? item : (item.url || item.path || item.value?.url || item.value?.path);
    if (typeof candidate === 'string' && candidate.toLowerCase().includes('.glb')) {
      return candidate.startsWith('http') ? candidate : `${base}/gradio_api/file=${candidate}`;
    }
  }
  return null;
}

// ==================================================
// PROVIDER 1A: FREE-TIER TRELLIS.2 (120s ZeroGPU — works on FREE HF accounts!)
// ==================================================
async function runTrellis2Free120s(imageDataUri, opts, onProgress) {
  const base = 'https://prithivmlmods-trellis-2-text-to-3d.hf.space';
  const hfToken = (opts && opts.apiKey) || process.env.HF_TOKEN || '';
  const authHeaders = hfToken ? { Authorization: `Bearer ${hfToken}` } : {};
  const sessionHash = crypto.randomBytes(6).toString('hex');

  onProgress(14, 'Starting Free-Tier TRELLIS.2 (120s GPU)...');
  const ids = await getSpaceFnIds(base, ['start_session', 'preprocess_image', 'generate_3d'], authHeaders);
  if (ids.start_session == null || ids.generate_3d == null) {
    throw new Error('Free TRELLIS.2 mirror endpoints unavailable.');
  }

  await runGradioQueueStep(base, ids.start_session, [], sessionHash, authHeaders);

  onProgress(22, 'Uploading image to TRELLIS.2...');
  let inputFileData = await uploadToGradio(base, imageDataUri, authHeaders);

  if (ids.preprocess_image != null) {
    try {
      onProgress(28, 'AI removing background & centering subject...');
      const preOut = await runGradioQueueStep(base, ids.preprocess_image, [inputFileData], sessionHash, authHeaders);
      if (Array.isArray(preOut) && preOut[0] && preOut[0].path) {
        inputFileData = {
          path: preOut[0].path,
          url: preOut[0].url,
          orig_name: preOut[0].orig_name || 'preprocessed.png',
          meta: { _type: 'gradio.FileData' },
        };
      }
    } catch (preErr) {
      console.warn('[Free TRELLIS.2 preprocess skipped]:', preErr.message);
    }
  }

  const outData = await runGradioQueueStep(
    base,
    ids.generate_3d,
    [
      inputFileData,
      0,
      opts.resolution,
      opts.polycount,
      opts.textureSize,
      7.5, 0.7, 12, 5.0,
      7.5, 0.5, 12, 3.0,
      1.0, 0.0, 12, 3.0,
    ],
    sessionHash,
    authHeaders,
    onProgress
  );

  const glbUrl = extractGlbUrl(base, outData);
  if (!glbUrl) throw new Error('Free TRELLIS.2 finished without returning a .GLB file.');
  return glbUrl;
}

// ==================================================
// PROVIDER 1: FREE Microsoft TRELLIS.2 (+ Auto Backup to trellis-community/TRELLIS)
// ==================================================
async function runTrellis2(imageDataUri, opts, onProgress) {
  const base = 'https://microsoft-trellis-2.hf.space';
  const hfToken = (opts && opts.apiKey) || process.env.HF_TOKEN || '';
  const authHeaders = hfToken ? { Authorization: `Bearer ${hfToken}` } : {};
  const sessionHash = crypto.randomBytes(6).toString('hex');

  onProgress(14, 'Starting Free TRELLIS.2 session...');
  const ids = await getSpaceFnIds(base, ['start_session', 'preprocess_image', 'generate_glb'], authHeaders);
  if (ids.start_session == null || ids.generate_glb == null) {
    throw new Error('TRELLIS.2 endpoints changed.');
  }

  await runGradioQueueStep(base, ids.start_session, [], sessionHash, authHeaders);

  onProgress(22, 'Uploading image to TRELLIS.2...');
  let inputFileData = await uploadToGradio(base, imageDataUri, authHeaders);

  // Run TRELLIS.2 built-in AI preprocess_image for clean centering & subject isolation
  if (ids.preprocess_image != null) {
    try {
      onProgress(28, 'AI preprocessing & centering subject...');
      const preOut = await runGradioQueueStep(base, ids.preprocess_image, [inputFileData], sessionHash, authHeaders);
      if (Array.isArray(preOut) && preOut[0] && preOut[0].path) {
        inputFileData = {
          path: preOut[0].path,
          url: preOut[0].url,
          orig_name: preOut[0].orig_name || 'preprocessed.png',
          meta: { _type: 'gradio.FileData' },
        };
      }
    } catch (preErr) {
      console.warn('[TRELLIS.2 preprocess_image skipped]:', preErr.message);
    }
  }

  const outData = await runGradioQueueStep(
    base,
    ids.generate_glb,
    [
      inputFileData,
      0, opts.resolution, 7.5, 0.7, 12, 5.0,
      7.5, 0.5, 12, 3.0,
      1.0, 0.0, 12, 3.0,
      opts.polycount, opts.textureSize,
    ],
    sessionHash,
    authHeaders,
    onProgress
  );

  const glbUrl = extractGlbUrl(base, outData);
  if (!glbUrl) throw new Error('TRELLIS.2 finished without returning a .GLB file.');
  return glbUrl;
}

async function runTrellisCommunityBackup(imageDataUri, opts, onProgress) {
  const base = 'https://trellis-community-trellis.hf.space';
  const hfToken = (opts && opts.apiKey) || process.env.HF_TOKEN || '';
  const authHeaders = hfToken ? { Authorization: `Bearer ${hfToken}` } : {};
  const sessionHash = crypto.randomBytes(6).toString('hex');

  onProgress(20, 'Switching to backup Free TRELLIS GPU...');
  const ids = await getSpaceFnIds(base, ['start_session', 'generate_and_extract_glb'], authHeaders);
  if (ids.start_session == null || ids.generate_and_extract_glb == null) {
    throw new Error('Backup TRELLIS Space unavailable.');
  }

  await runGradioQueueStep(base, ids.start_session, [], sessionHash, authHeaders);
  const fileData = await uploadToGradio(base, imageDataUri, authHeaders);

  const outData = await runGradioQueueStep(
    base,
    ids.generate_and_extract_glb,
    [fileData, [], null, 0, 7.5, 12, 3.0, 12, 'stochastic', opts.polycount >= 400000 ? 0.85 : (opts.polycount <= 150000 ? 0.96 : 0.92), Math.min(2048, opts.textureSize)],
    sessionHash,
    authHeaders,
    onProgress
  );

  const glbUrl = extractGlbUrl(base, outData);
  if (!glbUrl) throw new Error('Backup TRELLIS finished without returning a .GLB file.');
  return glbUrl;
}

async function runFreeTrellis(imageDataUri, opts, onProgress) {
  try {
    const glbUrl = await runTrellis2Free120s(imageDataUri, opts, onProgress);
    return {
      glbUrl,
      engineUsed: `TRELLIS.2 HQ (${Math.round(opts.polycount / 1000)}K · ${opts.resolution} · ${opts.textureSize}px)`,
    };
  } catch (freeErr) {
    console.warn('[Free 120s TRELLIS.2 failed, trying official microsoft/TRELLIS.2]:', freeErr.message);
    const glbUrl = await runTrellis2(imageDataUri, opts, onProgress);
    return {
      glbUrl,
      engineUsed: `TRELLIS.2 Official (${Math.round(opts.polycount / 1000)}K · ${opts.resolution} · ${opts.textureSize}px)`,
    };
  }
}

// ==================================================
// PAID PROVIDERS (Meshy v2 / Tripo3D v3 / fal.ai)
// ==================================================
async function runMeshy(imageDataUri, enablePbr, userKey, onProgress) {
  const key = userKey || process.env.MESHY_API_KEY;
  if (!key) throw new Error('MESHY_API_KEY is not set on the server (.env).');

  onProgress(15, 'Creating Meshy v2 3D task...');
  const createRes = await fetchWithTimeout('https://api.meshy.ai/openapi/v2/image-to-3d', {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_url: imageDataUri, should_texture: true, enable_pbr: Boolean(enablePbr) }),
  }, 30000);
  if (!createRes.ok) throw new Error(`Meshy create failed (${createRes.status})`);
  const created = await createRes.json();
  const taskId = created.result || created.id;
  if (!taskId) throw new Error('Meshy did not return a task ID.');

  for (let i = 0; i < 60; i++) {
    await sleep(3000);
    const pollRes = await fetchWithTimeout(`https://api.meshy.ai/openapi/v2/tasks/${taskId}`, {
      headers: { Authorization: `Bearer ${key}` },
    }, 20000);
    if (!pollRes.ok) throw new Error(`Meshy poll failed (${pollRes.status})`);
    const task = await pollRes.json();
    onProgress(Math.max(20, Math.min(92, task.progress || 25)), `Meshy 3D: ${task.status || 'processing'}`);
    if (task.status === 'SUCCEEDED') {
      const glb = task.output?.model_urls?.glb || task.model_urls?.glb;
      if (!glb) throw new Error('Meshy succeeded without a GLB URL.');
      return glb;
    }
    if (task.status === 'FAILED' || task.status === 'EXPIRED') {
      throw new Error(task.task_error?.message || 'Meshy task failed.');
    }
  }
  throw new Error('Meshy task timed out.');
}

async function runTripo(imageDataUri, enablePbr, userKey, onProgress) {
  const key = userKey || process.env.TRIPO_API_KEY;
  if (!key) throw new Error('TRIPO_API_KEY is not set on the server (.env).');

  onProgress(15, 'Creating Tripo3D v3 task...');
  const createRes = await fetchWithTimeout('https://openapi.tripo3d.ai/v3/generation/image-to-model', {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ input: imageDataUri, pbr: Boolean(enablePbr) }),
  }, 30000);
  if (!createRes.ok) throw new Error(`Tripo3D create failed (${createRes.status})`);
  const created = await createRes.json();
  const taskId = created.data?.task_id;
  if (!taskId) throw new Error('Tripo3D did not return a task_id.');

  for (let i = 0; i < 60; i++) {
    await sleep(3000);
    const pollRes = await fetchWithTimeout(`https://openapi.tripo3d.ai/v3/tasks/${taskId}`, {
      headers: { Authorization: `Bearer ${key}` },
    }, 20000);
    if (!pollRes.ok) throw new Error(`Tripo3D poll failed (${pollRes.status})`);
    const task = await pollRes.json();
    const d = task.data || {};
    onProgress(Math.max(20, Math.min(92, d.progress || 25)), `Tripo3D: ${d.status || 'running'}`);
    if (d.status === 'success') {
      const glb = d.output?.model || d.output?.pbr_model;
      if (!glb) throw new Error('Tripo3D succeeded without a GLB URL.');
      return glb;
    }
    if (d.status === 'failed') throw new Error('Tripo3D generation failed.');
  }
  throw new Error('Tripo3D task timed out.');
}

async function runFal(imageDataUri, enablePbr, userKey, onProgress) {
  const key = userKey || process.env.FAL_KEY;
  if (!key) throw new Error('FAL_KEY is not set on the server (.env).');

  onProgress(15, 'Submitting to fal.ai Hunyuan3D v3...');
  const createRes = await fetchWithTimeout('https://queue.fal.run/fal-ai/hunyuan3d-v3/image-to-3d', {
    method: 'POST',
    headers: { Authorization: `Key ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ input_image_url: imageDataUri, enable_pbr: Boolean(enablePbr) }),
  }, 30000);
  if (!createRes.ok) throw new Error(`fal.ai create failed (${createRes.status})`);
  const queued = await createRes.json();
  if (!queued.status_url) throw new Error('fal.ai did not return status_url.');

  for (let i = 0; i < 60; i++) {
    await sleep(3000);
    const stRes = await fetchWithTimeout(queued.status_url, { headers: { Authorization: `Key ${key}` } }, 20000);
    const st = await stRes.json();
    onProgress(Math.min(90, 25 + i * 3), `fal.ai: ${st.status || 'IN_PROGRESS'}`);
    if (st.status === 'COMPLETED') {
      const finalRes = await fetchWithTimeout(queued.response_url, { headers: { Authorization: `Key ${key}` } }, 20000);
      const finalJson = await finalRes.json();
      const glb = finalJson.model_mesh?.url || finalJson.glb?.url;
      if (!glb) throw new Error('fal.ai completed without a GLB URL.');
      return glb;
    }
    if (st.status === 'FAILED') throw new Error('fal.ai generation failed.');
  }
  throw new Error('fal.ai task timed out.');
}

// ==================================================
// ROUTES
// ==================================================
app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    version: '2.7.0',
    providers: {
      free_trellis: true,
      hf_token_configured: Boolean(process.env.HF_TOKEN),
      meshy_configured: Boolean(process.env.MESHY_API_KEY),
      tripo_configured: Boolean(process.env.TRIPO_API_KEY),
      fal_configured: Boolean(process.env.FAL_KEY),
    },
  });
});

app.post('/api/3d/start', rateLimit, (req, res) => {
  const {
    provider = 'free_trellis',
    image_data_uri: imageDataUri,
    enable_pbr: enablePbr = true,
    polycount = 300000,
    resolution = '1024',
    texture_size: textureSize = 2048,
    api_key: userApiKey = '',
  } = req.body || {};
  const cleanUserKey = typeof userApiKey === 'string' ? userApiKey.trim().slice(0, 256) : '';
  const clampedPoly = Math.max(100000, Math.min(500000, Math.round(Number(polycount || 300000) / 10000) * 10000));
  const validRes = ['512', '1024', '1536'].includes(String(resolution)) ? String(resolution) : '1024';
  const validTex = [1024, 2048, 4096].includes(Number(textureSize)) ? Number(textureSize) : 2048;
  const opts = { polycount: clampedPoly, resolution: validRes, textureSize: validTex, apiKey: cleanUserKey };
  if (!imageDataUri) return res.status(400).json({ error: 'Missing image_data_uri in request body.' });
  if (!['free_trellis', 'meshy', 'tripo', 'fal'].includes(provider)) {
    return res.status(400).json({ error: `Unsupported provider: ${provider}` });
  }

  const jobId = crypto.randomUUID();
  jobs.set(jobId, {
    id: jobId,
    provider,
    status: 'queued',
    progress: 10,
    message: 'Job queued...',
    remoteGlbUrl: null,
    glb_url: null,
    error: null,
    updatedAt: Date.now(),
  });

  (async () => {
    const onProgress = (progress, message) => updateJob(jobId, { status: 'processing', progress, message });
    try {
      let remoteGlbUrl;
      let engineUsed = provider.toUpperCase();
      if (provider === 'free_trellis') {
        const resObj = await runFreeTrellis(imageDataUri, opts, onProgress);
        remoteGlbUrl = resObj.glbUrl;
        engineUsed = resObj.engineUsed;
      }
      else if (provider === 'meshy') remoteGlbUrl = await runMeshy(imageDataUri, enablePbr, cleanUserKey, onProgress);
      else if (provider === 'tripo') remoteGlbUrl = await runTripo(imageDataUri, enablePbr, cleanUserKey, onProgress);
      else if (provider === 'fal') remoteGlbUrl = await runFal(imageDataUri, enablePbr, cleanUserKey, onProgress);

      updateJob(jobId, {
        status: 'done',
        progress: 100,
        message: '3D model ready!',
        engineUsed,
        remoteGlbUrl,
        glb_url: `/api/3d/model/${encodeURIComponent(jobId)}`,
      });
    } catch (err) {
      console.error(`[Job ${jobId}] Error:`, err.message);
      updateJob(jobId, { status: 'error', error: err.message || '3D generation failed.' });
    }
  })();

  res.status(202).json({ jobId, status: 'queued' });
});

app.get('/api/3d/status/:jobId', (req, res) => {
  const job = jobs.get(req.params.jobId);
  if (!job) return res.status(404).json({ error: 'Job not found or expired.' });
  res.json({
    jobId: job.id,
    status: job.status,
    progress: job.progress,
    message: job.message,
    glb_url: job.glb_url,
    engine_used: job.engineUsed || null,
    error: job.error,
  });
});

app.get('/api/3d/model/:jobId', async (req, res) => {
  try {
    const job = jobs.get(req.params.jobId);
    if (!job || job.status !== 'done' || !job.remoteGlbUrl) {
      return res.status(404).json({ error: '3D model not found or expired.' });
    }
    const parsed = new URL(job.remoteGlbUrl);
    if (parsed.protocol !== 'https:') {
      return res.status(400).json({ error: 'Invalid upstream protocol.' });
    }

    const upstream = await fetchWithTimeout(job.remoteGlbUrl, {}, 30000);
    if (!upstream.ok) {
      return res.status(upstream.status).json({ error: `Upstream GLB fetch failed (${upstream.status})` });
    }
    const contentLen = Number(upstream.headers.get('content-length') || 0);
    if (contentLen > MAX_GLB_BYTES) {
      return res.status(413).json({ error: 'GLB file exceeds 65MB server limit.' });
    }

    // Low-RAM chunked streaming: verify first 12 bytes ('glTF') then stream directly
    const reader = upstream.body.getReader();
    req.on('close', () => { try { reader.cancel(); } catch (_) {} });
    let headerBuf = Buffer.alloc(0);
    let headersSent = false;
    let totalBytes = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = Buffer.from(value);
      totalBytes += chunk.length;
      if (totalBytes > MAX_GLB_BYTES) {
        try { reader.cancel(); } catch (_) {}
        if (!headersSent) return res.status(413).json({ error: 'GLB file exceeds 65MB server limit.' });
        return res.end();
      }
      if (!headersSent) {
        headerBuf = Buffer.concat([headerBuf, chunk]);
        if (headerBuf.length >= 12) {
          if (headerBuf.readUInt32LE(0) !== 0x46546c67) {
            try { reader.cancel(); } catch (_) {}
            return res.status(415).json({ error: 'Upstream file is not a valid binary GLB.' });
          }
          res.setHeader('Content-Type', 'model/gltf-binary');
          res.setHeader('Cache-Control', 'public, max-age=3600');
          if (contentLen > 0) res.setHeader('Content-Length', String(contentLen));
          headersSent = true;
          res.write(headerBuf);
          headerBuf = null;
        }
      } else {
        res.write(chunk);
      }
    }
    if (!headersSent) {
      return res.status(415).json({ error: 'Upstream file is empty or not a valid GLB.' });
    }
    res.end();
  } catch (err) {
    if (res.headersSent) return res.end();
    res.status(500).json({ error: 'Failed to stream GLB model.' });
  }
});

app.listen(PORT, () => {
  console.log(`Morph3D Studio v2.7 running on http://localhost:${PORT}`);
});
