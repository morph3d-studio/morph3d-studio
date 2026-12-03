# Morph3D Studio v2.1 Final — Browser Image-to-3D Web App

## What's New in v2.1 Final
- **Zero-SSRF Model Streaming (`/api/3d/model/:jobId`):** Works with every provider's CDN (Hugging Face, Meshy, Tripo3D, fal.ai) with zero open-proxy risk.
- **Deep WebGL GPU Cleanup:** Disposes cached PBR materials & textures on model switch to prevent mobile browser RAM leaks.
- **Live Cancel Button + `/api/health` Sync:** Cancel stuck requests anytime and see exact server provider status.
- **360° Turntable Video Export (`.webm`):** Record a smooth 4-second spinning showcase video directly in the browser.
