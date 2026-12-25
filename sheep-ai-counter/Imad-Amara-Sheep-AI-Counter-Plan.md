# Sheep AI Counter — Imad Amara

## Goal
Count sheep entering and leaving the barn, track movement, alert on missing/unusual movement.

## Architecture
Barn door camera -> XVR (recording) + RTSP stream -> AI counter (YOLO + tracker) -> count in/out -> dashboard + alerts

## Phases
1. Sample video test: detect sheep, draw counting line, count crossings both directions.
2. Tune: camera angle top-down at door, narrow passage, good light.
3. Live: small PC / mini-PC near XVR running the counter 24/7.
4. Alerts: Telegram/WhatsApp message + daily in/out report.

## Needed from Imad
- 1-2 minute video of sheep passing the barn door.
- Camera model on barn door + XVR local IP when on site.

## Live requirement (2026-12-19)
Imad wants AI connected directly to the camera, analyzing live — not offline video.
Route: XVR RTSP stream (channel of barn camera) -> always-on mini-PC on same network
running sheep_counter.py -> live in/out counts + alerts. DMSS stays for viewing.
Blockers: XVR local IP + admin credentials (secure entry), mini-PC on site, internet for alerts.
