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
const MAX_GLB_BYTES = 30 * 1024 * 1024;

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
// PROVIDERS
// ==================================================
async function runFreeTrellis(imageDataUri, onProgress) {
  const base = 'https://microsoft-trellis-2.hf.space';
  const authHeaders = process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {};

  onProgress(15, 'Uploading image to Free TRELLIS.2 AI...');
  const { buffer, mime } = dataUriToBuffer(imageDataUri);
  const fd = new FormData();
  fd.append('files', new Blob([buffer], { type: mime }), 'input.png');

  const upRes = await fetchWithTimeout(`${base}/gradio_api/upload`, {
    method: 'POST', headers: authHeaders, body: fd,
  }, 30000);
  if (!upRes.ok) throw new Error(`TRELLIS.2 upload failed (${upRes.status})`);
  const upJson = await upRes.json();
  const uploadedPath = Array.isArray(upJson) ? upJson[0] : upJson.path;
  if (!uploadedPath) throw new Error('TRELLIS.2 did not return an uploaded file path.');

  onProgress(32, 'Queued on Free ZeroGPU (30-90s)...');
  const callRes = await fetchWithTimeout(`${base}/gradio_api/call/generate_glb`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders },
    body: JSON.stringify({
      data: [
        { path: uploadedPath, meta: { _type: 'gradio.FileData' }, orig_name: 'input.png' },
        0, '1024', 7.5, 0.7, 12, 5.0,
        7.5, 0.5, 12, 3.0,
        1.0, 0.0, 12, 3.0,
        300000, 2048,
      ],
    }),
  }, 30000);
  if (!callRes.ok) throw new Error(`TRELLIS.2 queue error (${callRes.status})`);
  const { event_id: eventId } = await callRes.json();
  if (!eventId) throw new Error('TRELLIS.2 did not return an event_id.');

  onProgress(55, 'Generating 360° 3D mesh on Free GPU...');
  const streamRes = await fetchWithTimeout(`${base}/gradio_api/call/generate_glb/${eventId}`, {
    headers: authHeaders,
  }, 180000);
  if (!streamRes.ok) throw new Error(`TRELLIS.2 stream error (${streamRes.status})`);
  const sseText = await streamRes.text();

  let completeData = null;
  let errMsg = null;
  for (const blk of sseText.split('\n\n')) {
    if (blk.includes('event: error')) {
      const m = blk.match(/data:\s*(.*)/);
      errMsg = m ? m[1] : 'Free ZeroGPU quota busy. Try again shortly or set HF_TOKEN.';
    }
    if (blk.includes('event: complete')) {
      const m = blk.match(/data:\s*(.*)/);
      if (m) { try { completeData = JSON.parse(m[1]); } catch (_) {} }
    }
  }
  if (errMsg && !completeData) throw new Error(errMsg);
  const out = Array.isArray(completeData) ? completeData[0] : null;
  const glbUrl = out?.url || (out?.path ? `${base}/gradio_api/file=${out.path}` : null);
  if (!glbUrl) throw new Error('TRELLIS.2 completed without returning a GLB URL.');
  return glbUrl;
}

async function runMeshy(imageDataUri, enablePbr, onProgress) {
  const key = process.env.MESHY_API_KEY;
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

async function runTripo(imageDataUri, enablePbr, onProgress) {
  const key = process.env.TRIPO_API_KEY;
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

async function runFal(imageDataUri, enablePbr, onProgress) {
  const key = process.env.FAL_KEY;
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
    version: '2.1.0',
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
  const { provider = 'free_trellis', image_data_uri: imageDataUri, enable_pbr: enablePbr = true } = req.body || {};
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
      if (provider === 'free_trellis') remoteGlbUrl = await runFreeTrellis(imageDataUri, onProgress);
      else if (provider === 'meshy') remoteGlbUrl = await runMeshy(imageDataUri, enablePbr, onProgress);
      else if (provider === 'tripo') remoteGlbUrl = await runTripo(imageDataUri, enablePbr, onProgress);
      else if (provider === 'fal') remoteGlbUrl = await runFal(imageDataUri, enablePbr, onProgress);

      updateJob(jobId, {
        status: 'done',
        progress: 100,
        message: '3D model ready!',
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
    error: job.error,
  });
});

// Zero-SSRF Model Streamer (streams ONLY server-verified URLs tied to a real jobId)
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
      return res.status(413).json({ error: 'GLB file exceeds 30MB server limit.' });
    }

    const buf = Buffer.from(await upstream.arrayBuffer());
    if (buf.length > MAX_GLB_BYTES) {
      return res.status(413).json({ error: 'GLB file exceeds 30MB server limit.' });
    }
    if (buf.length < 12 || buf.readUInt32LE(0) !== 0x46546c67) {
      return res.status(415).json({ error: 'Upstream file is not a valid binary GLB.' });
    }

    res.setHeader('Content-Type', 'model/gltf-binary');
    res.setHeader('Cache-Control', 'public, max-age=3600');
    res.send(buf);
  } catch (err) {
    res.status(500).json({ error: 'Failed to stream GLB model.' });
  }
});

app.listen(PORT, () => {
  console.log(`Morph3D Studio v2.1 Final running on http://localhost:${PORT}`);
});
