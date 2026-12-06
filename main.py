import datetime
import math
import os
import shutil
import uuid
from typing import Optional
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS
from ultralytics import YOLO

try:
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
except ImportError:
    ProxyHeadersMiddleware = None

app = FastAPI(title="CivicEye Offline Pro API")

if ProxyHeadersMiddleware is not None:
    app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
PLATE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
)

# (base_priority [1=highest..6=lowest], authority, base_fix_hours)
CLASS_CONFIG = {
    "fire": (1, "Fire & Emergency Services", 1.5),
    "fallen_tree": (2, "Disaster Management / Parks Dept", 5.0),
    "water_logging": (3, "Stormwater & Drainage Authority", 6.0),
    "pothole": (4, "Roads & Highways Department", 18.0),
    "broken_streetlight": (5, "Electrical & Street Lighting Dept", 8.0),
    "garbage": (6, "Municipal Solid Waste Management", 4.0),
}

reports_db = []
history_log = []  # Tracks past reports for predictive recurring alerts & fix-time averages


def distance_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _dms_to_deg(dms, ref: Optional[str]) -> Optional[float]:
    if not dms or len(dms) < 3:
        return None
    try:
        deg = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
        if ref in ("S", "W"):
            deg = -deg
        return deg
    except Exception:
        return None


def check_photo_freshness(
    img_path: str,
    lat: float,
    lon: float,
    max_age_hours: float = 24.0,
    max_dist_m: float = 250.0,
):
    """Checks EXIF timestamp and GPS against current time and report location."""
    try:
        with Image.open(img_path) as im:
            exif = im.getexif()
            if not exif:
                return {
                    "ok": True,
                    "note": "No EXIF metadata found (allowed in offline/demo mode).",
                }

            dt_str = exif.get(36867) or exif.get(306)  # DateTimeOriginal or DateTime
            if dt_str:
                parsed = datetime.datetime.strptime(str(dt_str), "%Y:%m:%d %H:%M:%S")
                age_hours = (datetime.datetime.now() - parsed).total_seconds() / 3600.0
                if age_hours > max_age_hours:
                    return {
                        "ok": False,
                        "reason": f"Photo is too old ({age_hours:.1f}h old; limit is {max_age_hours}h).",
                    }

            gps_ifd = exif.get_ifd(34853)
            if gps_ifd:
                gps_named = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
                exif_lat = _dms_to_deg(
                    gps_named.get("GPSLatitude"), gps_named.get("GPSLatitudeRef")
                )
                exif_lon = _dms_to_deg(
                    gps_named.get("GPSLongitude"), gps_named.get("GPSLongitudeRef")
                )
                if exif_lat is not None and exif_lon is not None:
                    drift_m = distance_meters(lat, lon, exif_lat, exif_lon)
                    if drift_m > max_dist_m:
                        return {
                            "ok": False,
                            "reason": f"Photo GPS is {drift_m:.0f}m away from reported location (limit {max_dist_m:.0f}m).",
                        }
    except Exception:
        pass
    return {"ok": True, "note": "Freshness check passed."}


def blur_faces_and_plates(img_path: str):
    """Privacy protection: blurs detected faces and number plates in-place."""
    img = cv2.imread(img_path)
    if img is None:
        return {"faces_blurred": 0, "plates_blurred": 0}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = (
        FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30)
        )
        if not FACE_CASCADE.empty()
        else []
    )
    plates = (
        PLATE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=4, minSize=(40, 15)
        )
        if not PLATE_CASCADE.empty()
        else []
    )

    for (x, y, w, h) in faces:
        roi = img[y : y + h, x : x + w]
        img[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (31, 31), 0)

    for (x, y, w, h) in plates:
        roi = img[y : y + h, x : x + w]
        img[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (25, 25), 0)

    cv2.imwrite(img_path, img)
    return {"faces_blurred": len(faces), "plates_blurred": len(plates)}


def time_boost_amount(now: datetime.datetime) -> tuple[int, Optional[str]]:
    """Higher boost during busy changeover, lunch, or exam hours."""
    hm = now.hour * 60 + now.minute
    if 480 <= hm <= 600:  # 08:00 - 10:00 morning changeover / exams
        return 1, "Peak morning changeover / exam window"
    if 750 <= hm <= 840:  # 12:30 - 14:00 lunch rush
        return 1, "Peak lunch hour traffic"
    if 930 <= hm <= 1050:  # 15:30 - 17:30 afternoon changeover
        return 1, "Peak afternoon changeover window"
    return 0, None


def estimate_fix_hours(issue_type: str, base_hours: float) -> float:
    past_durations = [
        h["fix_hours"] for h in history_log if h["issue_type"] == issue_type
    ]
    if not past_durations:
        return round(base_hours, 1)
    avg_past = sum(past_durations) / len(past_durations)
    return round(0.6 * base_hours + 0.4 * avg_past, 1)


def predictive_alert(
    issue_type: str, lat: float, lon: float, now: datetime.datetime
) -> Optional[str]:
    nearby_same = [
        h
        for h in history_log
        if h["issue_type"] == issue_type
        and distance_meters(lat, lon, h["lat"], h["lon"]) <= 150.0
    ]
    monsoon_match = issue_type in ("water_logging", "fallen_tree") and now.month in (
        6,
        7,
        8,
        9,
    )
    if len(nearby_same) >= 2 or monsoon_match:
        return (
            f"Recurring risk alert: '{issue_type}' has {len(nearby_same)} prior report(s) within 150m"
            + (" during monsoon season." if monsoon_match else ".")
        )
    return None


def compute_final_priority(
    base_priority: int,
    report_count: int,
    time_boost: int,
    accessibility_blocked: bool,
) -> int:
    crowd_boost = (report_count - 1) // 2
    access_boost = 1 if accessibility_blocked else 0
    return max(1, base_priority - crowd_boost - time_boost - access_boost)


@app.get("/health")
def health():
    return {"status": "ok", "classes": model.names}


@app.post("/report")
async def create_report(
    lat: float = Form(...),
    lon: float = Form(...),
    image: UploadFile = File(...),
    conf: float = Form(0.25),
    accessibility_blocked: bool = Form(False),
    strict_freshness: bool = Form(True),
):
    ext = os.path.splitext(image.filename or "report.jpg")[1] or ".jpg"
    img_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}{ext}")
    with open(img_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    # 1. Old / reused photo check via EXIF timestamp & GPS
    freshness = check_photo_freshness(img_path, lat, lon)
    if strict_freshness and not freshness["ok"]:
        raise HTTPException(status_code=400, detail=freshness["reason"])

    # 2. Privacy auto-blur for faces and number plates
    privacy_stats = blur_faces_and_plates(img_path)

    # 3. YOLO multi-hazard detection
    results = model.predict(source=img_path, conf=conf, verbose=False)
    boxes = results[0].boxes

    if len(boxes) == 0:
        return {
            "detected": False,
            "tickets_created": 0,
            "message": "No target civic issue detected above confidence threshold.",
            "privacy": privacy_stats,
            "freshness": freshness,
            "tickets": [],
        }

    # Collect unique detected classes (highest confidence per class)
    detected_by_class = {}
    for box in boxes:
        label = model.names[int(box.cls[0])]
        score = float(box.conf[0])
        if label not in detected_by_class or score > detected_by_class[label]:
            detected_by_class[label] = score

    now = datetime.datetime.now()
    t_boost, t_reason = time_boost_amount(now)
    created_tickets = []

    # 4. Create / merge a separate ticket per detected hazard
    for issue_type, confidence in detected_by_class.items():
        base_priority, authority, base_hours = CLASS_CONFIG.get(
            issue_type, (6, "General Municipal Desk", 6.0)
        )
        est_hours = estimate_fix_hours(issue_type, base_hours)
        alert_msg = predictive_alert(issue_type, lat, lon, now)

        merged_existing = None
        for existing in reports_db:
            if existing["issue_type"] == issue_type:
                dist = distance_meters(lat, lon, existing["lat"], existing["lon"])
                if dist <= 150.0:
                    existing["report_count"] += 1
                    existing["accessibility_blocked"] = (
                        existing["accessibility_blocked"] or accessibility_blocked
                    )
                    existing["priority"] = compute_final_priority(
                        existing["base_priority"],
                        existing["report_count"],
                        t_boost,
                        existing["accessibility_blocked"],
                    )
                    existing["estimated_fix_hours"] = est_hours
                    if alert_msg:
                        existing["predictive_alert"] = alert_msg
                    merged_existing = (existing, round(dist, 1))
                    break

        history_log.append(
            {
                "issue_type": issue_type,
                "lat": lat,
                "lon": lon,
                "fix_hours": est_hours,
                "timestamp": now.isoformat(),
            }
        )

        if merged_existing:
            rep, dist_m = merged_existing
            created_tickets.append(
                {
                    "duplicate_merged": True,
                    "distance_meters": dist_m,
                    "time_boost_reason": t_reason,
                    "estimated_fix_text": f"Likely fixed in about {rep['estimated_fix_hours']} hours.",
                    "predictive_alert": rep.get("predictive_alert"),
                    "report": rep,
                }
            )
        else:
            entry = {
                "id": str(uuid.uuid4())[:8],
                "issue_type": issue_type,
                "confidence": round(confidence, 3),
                "authority": authority,
                "base_priority": base_priority,
                "report_count": 1,
                "accessibility_blocked": accessibility_blocked,
                "priority": compute_final_priority(
                    base_priority, 1, t_boost, accessibility_blocked
                ),
                "estimated_fix_hours": est_hours,
                "predictive_alert": alert_msg,
                "lat": lat,
                "lon": lon,
            }
            reports_db.append(entry)
            created_tickets.append(
                {
                    "duplicate_merged": False,
                    "time_boost_reason": t_reason,
                    "estimated_fix_text": f"Likely fixed in about {est_hours} hours.",
                    "predictive_alert": alert_msg,
                    "report": entry,
                }
            )

    return {
        "detected": True,
        "tickets_created": len(created_tickets),
        "privacy": privacy_stats,
        "freshness": freshness,
        "tickets": created_tickets,
    }


@app.get("/reports")
def get_reports():
    return sorted(
        reports_db,
        key=lambda r: (
            r["priority"],
            0 if r.get("accessibility_blocked") else 1,
            -r["report_count"],
        ),
    )


@app.get("/", response_class=HTMLResponse)
def ui():
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>CivicEye Offline Pro — Smart AI Triage</title>
  <style>
    :root {
      --bg-deep: #070b14;
      --bg-surface: rgba(255, 255, 255, 0.065);
      --border-glass: rgba(255, 255, 255, 0.14);
      --border-highlight: rgba(255, 255, 255, 0.28);
      --text-primary: #f5f7fb;
      --text-secondary: rgba(235, 240, 252, 0.66);
      --text-muted: rgba(235, 240, 252, 0.42);
      --accent-blue: #0a84ff;
      --accent-cyan: #5ac8fa;
      --accent-green: #30d158;
      --accent-orange: #ff9f0a;
      --accent-red: #ff453a;
      --accent-purple: #bf5af2;
      --spring-smooth: cubic-bezier(0.22, 1, 0.36, 1);
      --spring-bounce: cubic-bezier(0.34, 1.45, 0.64, 1);
      --ios-ease: cubic-bezier(0.25, 0.1, 0.25, 1);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      -webkit-tap-highlight-color: transparent;
    }

    html, body {
      min-height: 100%;
      background: var(--bg-deep);
      color: var(--text-primary);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      -webkit-font-smoothing: antialiased;
      overflow-x: hidden;
    }

    .ambient-bg {
      position: fixed;
      inset: 0;
      z-index: 0;
      pointer-events: none;
      overflow: hidden;
      background:
        radial-gradient(circle at 15% 15%, rgba(10, 132, 255, 0.22), transparent 46%),
        radial-gradient(circle at 85% 20%, rgba(90, 200, 250, 0.14), transparent 42%),
        radial-gradient(circle at 75% 85%, rgba(191, 90, 242, 0.16), transparent 48%),
        radial-gradient(circle at 20% 85%, rgba(48, 209, 88, 0.10), transparent 45%),
        #070b14;
    }

    .ambient-orb {
      position: absolute;
      width: 460px;
      height: 460px;
      border-radius: 50%;
      filter: blur(85px);
      opacity: 0.38;
      animation: orbFloat 16s ease-in-out infinite alternate;
    }

    .ambient-orb.one {
      background: rgba(10, 132, 255, 0.35);
      top: -120px;
      left: -100px;
    }

    .ambient-orb.two {
      background: rgba(90, 200, 250, 0.25);
      bottom: -140px;
      right: -100px;
      animation-delay: -8s;
    }

    @keyframes orbFloat {
      0% { transform: translate3d(0, 0, 0) scale(1); }
      100% { transform: translate3d(40px, 30px, 0) scale(1.08); }
    }

    .app-shell {
      position: relative;
      z-index: 1;
      max-width: 820px;
      margin: 0 auto;
      min-height: 100vh;
      padding: 24px 18px 124px;
      display: flex;
      flex-direction: column;
    }

    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 6px 4px 20px;
      opacity: 0;
      transform: translateY(-10px);
      animation: fadeDown 0.6s var(--spring-smooth) forwards;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 11px;
    }

    .brand-icon {
      width: 38px;
      height: 38px;
      border-radius: 12px;
      background: linear-gradient(145deg, #0a84ff, #5ac8fa);
      display: grid;
      place-items: center;
      box-shadow: 0 8px 22px rgba(10, 132, 255, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.4);
    }

    .brand-icon svg {
      width: 20px;
      height: 20px;
      color: #fff;
    }

    .brand-text h1 {
      font-size: 1.15rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .brand-text p {
      font-size: 0.76rem;
      color: var(--text-secondary);
      letter-spacing: 0.01em;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 7px 13px;
      border-radius: 999px;
      background: var(--bg-surface);
      border: 1px solid var(--border-glass);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      font-size: 0.76rem;
      font-weight: 500;
      color: var(--text-secondary);
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--accent-orange);
      box-shadow: 0 0 10px var(--accent-orange);
      transition: background 0.35s ease, box-shadow 0.35s ease;
    }

    .status-dot.online {
      background: var(--accent-green);
      box-shadow: 0 0 10px var(--accent-green);
    }

    .pages-stage {
      position: relative;
      flex: 1;
    }

    .page {
      position: absolute;
      inset: 0;
      opacity: 0;
      pointer-events: none;
      transform: translate3d(38px, 0, 0) scale(0.965);
      filter: blur(6px);
      transition:
        opacity 0.48s var(--spring-smooth),
        transform 0.56s var(--spring-smooth),
        filter 0.48s var(--spring-smooth);
      will-change: transform, opacity, filter;
    }

    .page.active {
      position: relative;
      opacity: 1;
      pointer-events: auto;
      transform: translate3d(0, 0, 0) scale(1);
      filter: blur(0);
    }

    .page.exit-left {
      position: absolute;
      opacity: 0;
      pointer-events: none;
      transform: translate3d(-38px, 0, 0) scale(0.965);
      filter: blur(6px);
    }

    .page.exit-right {
      position: absolute;
      opacity: 0;
      pointer-events: none;
      transform: translate3d(38px, 0, 0) scale(0.965);
      filter: blur(6px);
    }

    .glass-card {
      background: linear-gradient(180deg, rgba(255, 255, 255, 0.09) 0%, rgba(255, 255, 255, 0.045) 100%);
      border: 1px solid var(--border-glass);
      border-radius: 26px;
      padding: 22px;
      backdrop-filter: blur(28px) saturate(160%);
      -webkit-backdrop-filter: blur(28px) saturate(160%);
      box-shadow:
        0 20px 50px rgba(0, 0, 0, 0.35),
        inset 0 1px 0 rgba(255, 255, 255, 0.16);
    }

    .ios-btn {
      position: relative;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 9px;
      border: 1px solid rgba(255, 255, 255, 0.22);
      border-radius: 999px;
      padding: 14px 24px;
      font-family: inherit;
      font-size: 0.95rem;
      font-weight: 600;
      letter-spacing: -0.01em;
      color: #fff;
      cursor: pointer;
      user-select: none;
      overflow: hidden;
      backdrop-filter: blur(22px) saturate(180%);
      -webkit-backdrop-filter: blur(22px) saturate(180%);
      transform: translate3d(0, 0, 0) scale(1);
      transition:
        transform 0.42s var(--spring-bounce),
        box-shadow 0.42s var(--spring-smooth),
        background 0.3s ease,
        border-color 0.3s ease,
        opacity 0.25s ease;
      will-change: transform, box-shadow;
      animation: gentleFloat 4.2s ease-in-out infinite;
    }

    .ios-btn::before {
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(120deg, transparent 20%, rgba(255, 255, 255, 0.26) 50%, transparent 80%);
      transform: translateX(-130%);
      transition: transform 0.75s var(--spring-smooth);
      pointer-events: none;
    }

    .ios-btn:hover::before {
      transform: translateX(130%);
    }

    .ios-btn:hover {
      transform: translate3d(0, -3px, 0) scale(1.022);
    }

    .ios-btn:active {
      animation: none;
      transform: translate3d(0, 1px, 0) scale(0.945);
      transition: transform 0.14s var(--ios-ease);
    }

    .ios-btn:disabled {
      opacity: 0.48;
      cursor: not-allowed;
      animation: none;
      transform: none;
    }

    .ios-btn-primary {
      background: linear-gradient(180deg, rgba(28, 146, 255, 0.95) 0%, rgba(10, 118, 240, 0.92) 100%);
      box-shadow:
        0 14px 32px -6px rgba(10, 132, 255, 0.55),
        0 4px 12px rgba(0, 0, 0, 0.28),
        inset 0 1px 0 rgba(255, 255, 255, 0.42);
    }

    .ios-btn-primary:hover {
      box-shadow:
        0 20px 40px -6px rgba(10, 132, 255, 0.68),
        0 6px 16px rgba(0, 0, 0, 0.32),
        inset 0 1px 0 rgba(255, 255, 255, 0.5);
    }

    .ios-btn-glass {
      background: rgba(255, 255, 255, 0.10);
      box-shadow:
        0 12px 28px -8px rgba(0, 0, 0, 0.45),
        inset 0 1px 0 rgba(255, 255, 255, 0.24);
    }

    .ios-btn-glass:hover {
      background: rgba(255, 255, 255, 0.16);
      border-color: rgba(255, 255, 255, 0.34);
    }

    .ios-btn-capture {
      width: 68px;
      height: 68px;
      padding: 0;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.94);
      border: 4px solid rgba(255, 255, 255, 0.35);
      box-shadow:
        0 14px 34px rgba(0, 0, 0, 0.48),
        0 0 0 6px rgba(255, 255, 255, 0.12);
    }

    .ios-btn-capture::after {
      content: "";
      width: 52px;
      height: 52px;
      border-radius: 50%;
      border: 2px solid rgba(7, 11, 20, 0.14);
    }

    @keyframes gentleFloat {
      0%, 100% { transform: translate3d(0, 0, 0); }
      50% { transform: translate3d(0, -3px, 0); }
    }

    @keyframes fadeDown {
      to { opacity: 1; transform: translateY(0); }
    }

    .perm-wrapper {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      min-height: calc(100vh - 170px);
      text-align: center;
    }

    .perm-card {
      width: 100%;
      max-width: 460px;
      padding: 34px 26px 28px;
    }

    .perm-hero-badge {
      width: 72px;
      height: 72px;
      margin: 0 auto 20px;
      border-radius: 22px;
      background: linear-gradient(145deg, rgba(10, 132, 255, 0.25), rgba(90, 200, 250, 0.14));
      border: 1px solid rgba(90, 200, 250, 0.35);
      display: grid;
      place-items: center;
      box-shadow: 0 16px 36px rgba(10, 132, 255, 0.22);
      animation: gentleFloat 4.8s ease-in-out infinite;
    }

    .perm-hero-badge svg {
      width: 34px;
      height: 34px;
      color: var(--accent-cyan);
    }

    .perm-card h2 {
      font-size: 1.55rem;
      font-weight: 700;
      letter-spacing: -0.025em;
      margin-bottom: 10px;
    }

    .perm-card p.subtitle {
      font-size: 0.94rem;
      line-height: 1.5;
      color: var(--text-secondary);
      margin-bottom: 24px;
    }

    .perm-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-bottom: 26px;
      text-align: left;
    }

    .perm-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      padding: 14px 16px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.09);
      transition: border-color 0.35s ease, background 0.35s ease;
    }

    .perm-item.granted {
      background: rgba(48, 209, 88, 0.10);
      border-color: rgba(48, 209, 88, 0.34);
    }

    .perm-item.denied {
      background: rgba(255, 159, 10, 0.10);
      border-color: rgba(255, 159, 10, 0.32);
    }

    .perm-item-left {
      display: flex;
      align-items: center;
      gap: 13px;
    }

    .perm-icon {
      width: 40px;
      height: 40px;
      border-radius: 12px;
      background: rgba(255, 255, 255, 0.08);
      display: grid;
      place-items: center;
      color: var(--accent-cyan);
      flex-shrink: 0;
    }

    .perm-item h3 {
      font-size: 0.94rem;
      font-weight: 600;
      margin-bottom: 2px;
    }

    .perm-item span {
      font-size: 0.78rem;
      color: var(--text-secondary);
    }

    .perm-state {
      font-size: 0.76rem;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
      color: var(--text-secondary);
      white-space: nowrap;
    }

    .perm-item.granted .perm-state {
      background: rgba(48, 209, 88, 0.22);
      color: #70f091;
    }

    .perm-item.denied .perm-state {
      background: rgba(255, 159, 10, 0.22);
      color: #ffbe4d;
    }

    .perm-actions {
      display: flex;
      flex-direction: column;
      gap: 12px;
      align-items: center;
    }

    .perm-actions .ios-btn-primary {
      width: 100%;
    }

    .subtle-link {
      background: none;
      border: none;
      color: var(--text-secondary);
      font-family: inherit;
      font-size: 0.82rem;
      cursor: pointer;
      padding: 6px 12px;
      transition: color 0.2s ease;
    }

    .subtle-link:hover {
      color: var(--text-primary);
    }

    .stack {
      display: flex;
      flex-direction: column;
      gap: 18px;
    }

    .section-label {
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-secondary);
      margin-bottom: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .media-stage {
      position: relative;
      border-radius: 20px;
      overflow: hidden;
      border: 1.5px dashed rgba(255, 255, 255, 0.22);
      background: rgba(0, 0, 0, 0.34);
      min-height: 270px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      transition: border-color 0.3s ease, background 0.3s ease, transform 0.35s var(--spring-smooth);
      cursor: pointer;
    }

    .media-stage.dragover {
      border-color: var(--accent-cyan);
      background: rgba(10, 132, 255, 0.14);
      transform: scale(1.012);
    }

    .media-stage.has-media {
      border-style: solid;
      border-color: rgba(255, 255, 255, 0.16);
    }

    #cameraVideo, #imagePreview {
      width: 100%;
      max-height: 360px;
      object-fit: cover;
      display: none;
      border-radius: 18px;
    }

    #cameraVideo.visible, #imagePreview.visible {
      display: block;
    }

    .drop-placeholder {
      padding: 34px 20px;
      text-align: center;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 10px;
    }

    .drop-placeholder.hidden {
      display: none;
    }

    .drop-icon {
      width: 54px;
      height: 54px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.08);
      display: grid;
      place-items: center;
      color: var(--accent-cyan);
      margin-bottom: 4px;
    }

    .drop-placeholder strong {
      font-size: 1rem;
      font-weight: 600;
    }

    .drop-placeholder span {
      font-size: 0.84rem;
      color: var(--text-secondary);
    }

    .camera-overlay-bar {
      position: absolute;
      bottom: 14px;
      left: 0;
      right: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      pointer-events: none;
    }

    .camera-overlay-bar .ios-btn {
      pointer-events: auto;
    }

    .file-pill {
      margin-top: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 14px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.06);
      font-size: 0.82rem;
      color: var(--text-secondary);
    }

    .file-pill.hidden {
      display: none;
    }

    .coords-grid {
      display: grid;
      grid-template-columns: 1fr 1fr 0.8fr auto;
      gap: 12px;
      align-items: end;
    }

    @media (max-width: 660px) {
      .coords-grid {
        grid-template-columns: 1fr 1fr;
      }
      .coords-grid .gps-btn-wrap {
        grid-column: 1 / -1;
      }
      .coords-grid .gps-btn-wrap .ios-btn {
        width: 100%;
      }
    }

    .field label {
      display: block;
      font-size: 0.76rem;
      color: var(--text-secondary);
      margin-bottom: 6px;
      padding-left: 4px;
    }

    .ios-input {
      width: 100%;
      padding: 13px 15px;
      border-radius: 16px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(0, 0, 0, 0.28);
      color: var(--text-primary);
      font-family: inherit;
      font-size: 0.94rem;
      outline: none;
      transition: border-color 0.25s ease, box-shadow 0.25s ease, background 0.25s ease;
    }

    .ios-input:focus {
      border-color: var(--accent-blue);
      background: rgba(10, 132, 255, 0.08);
      box-shadow: 0 0 0 4px rgba(10, 132, 255, 0.18);
    }

    .switches-grid {
      margin-top: 16px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }

    @media (max-width: 640px) {
      .switches-grid {
        grid-template-columns: 1fr;
      }
    }

    .ios-switch-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 14px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.045);
      border: 1px solid rgba(255, 255, 255, 0.09);
      cursor: pointer;
      user-select: none;
      transition: border-color 0.25s ease, background 0.25s ease;
    }

    .ios-switch-row:hover {
      background: rgba(255, 255, 255, 0.075);
      border-color: rgba(255, 255, 255, 0.18);
    }

    .ios-switch-text strong {
      display: block;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--text-primary);
    }

    .ios-switch-text span {
      display: block;
      font-size: 0.74rem;
      color: var(--text-secondary);
      margin-top: 2px;
    }

    .ios-switch {
      position: relative;
      width: 46px;
      height: 28px;
      flex-shrink: 0;
    }

    .ios-switch input {
      opacity: 0;
      width: 0;
      height: 0;
    }

    .ios-slider {
      position: absolute;
      inset: 0;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.18);
      transition: background 0.3s var(--spring-smooth);
    }

    .ios-slider::before {
      content: "";
      position: absolute;
      width: 22px;
      height: 22px;
      left: 3px;
      top: 3px;
      border-radius: 50%;
      background: #fff;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
      transition: transform 0.36s var(--spring-bounce);
    }

    .ios-switch input:checked + .ios-slider {
      background: var(--accent-green);
    }

    .ios-switch input:checked + .ios-slider::before {
      transform: translateX(18px);
    }

    .submit-row {
      display: flex;
      justify-content: center;
      margin-top: 6px;
    }

    .submit-row .ios-btn-primary {
      width: 100%;
      padding: 16px 26px;
      font-size: 1rem;
    }

    .result-card {
      display: none;
      opacity: 0;
      transform: translate3d(0, 22px, 0) scale(0.95);
    }

    .result-card.show {
      display: block;
      animation: resultPopIn 0.6s var(--spring-bounce) forwards;
    }

    @keyframes resultPopIn {
      0% {
        opacity: 0;
        transform: translate3d(0, 24px, 0) scale(0.94);
        filter: blur(4px);
      }
      100% {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
        filter: blur(0);
      }
    }

    .result-top-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }

    .privacy-strip {
      font-size: 0.78rem;
      color: var(--text-secondary);
      padding: 6px 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.1);
    }

    .tickets-stack {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .ticket-card {
      padding: 16px 18px;
      border-radius: 20px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.11);
      opacity: 0;
      transform: translate3d(0, 14px, 0) scale(0.97);
      animation: cardSlideUp 0.48s var(--spring-smooth) forwards;
      animation-delay: calc(var(--i, 0) * 70ms);
    }

    .result-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }

    .issue-title {
      font-size: 1.24rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      text-transform: capitalize;
    }

    .badges-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 8px;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.01em;
      border: 1px solid transparent;
    }

    .badge-dup {
      background: rgba(255, 159, 10, 0.18);
      border-color: rgba(255, 159, 10, 0.36);
      color: #ffc566;
    }

    .badge-new {
      background: rgba(48, 209, 88, 0.18);
      border-color: rgba(48, 209, 88, 0.36);
      color: #6df08e;
    }

    .badge-boost {
      background: rgba(191, 90, 242, 0.2);
      border-color: rgba(191, 90, 242, 0.42);
      color: #e09eff;
    }

    .badge-access {
      background: rgba(90, 200, 250, 0.18);
      border-color: rgba(90, 200, 250, 0.36);
      color: #8ce0ff;
    }

    .badge-none {
      background: rgba(142, 142, 147, 0.22);
      border-color: rgba(142, 142, 147, 0.38);
      color: #d1d5db;
    }

    .badge-reject {
      background: rgba(255, 69, 58, 0.2);
      border-color: rgba(255, 69, 58, 0.4);
      color: #ff8a82;
    }

    .prio-pill {
      padding: 7px 14px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
      letter-spacing: 0.03em;
      white-space: nowrap;
    }

    .prio-1 { background: rgba(255, 69, 58, 0.22); color: #ff7b73; border: 1px solid rgba(255, 69, 58, 0.45); }
    .prio-2 { background: rgba(255, 159, 10, 0.22); color: #ffb946; border: 1px solid rgba(255, 159, 10, 0.45); }
    .prio-3 { background: rgba(255, 214, 10, 0.18); color: #ffe159; border: 1px solid rgba(255, 214, 10, 0.4); }
    .prio-4 { background: rgba(10, 132, 255, 0.22); color: #64b5ff; border: 1px solid rgba(10, 132, 255, 0.45); }
    .prio-5 { background: rgba(90, 200, 250, 0.18); color: #8ad9ff; border: 1px solid rgba(90, 200, 250, 0.38); }
    .prio-6 { background: rgba(142, 142, 147, 0.22); color: #c7c7cc; border: 1px solid rgba(142, 142, 147, 0.4); }
    .prio-none { background: rgba(100, 116, 139, 0.22); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.35); }

    .result-meta {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
    }

    .meta-box {
      padding: 11px 13px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .meta-box small {
      display: block;
      font-size: 0.7rem;
      color: var(--text-muted);
      margin-bottom: 3px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .meta-box strong {
      font-size: 0.9rem;
      font-weight: 600;
      color: var(--text-primary);
    }

    .alert-banner {
      margin-top: 10px;
      padding: 10px 13px;
      border-radius: 13px;
      background: rgba(255, 159, 10, 0.13);
      border: 1px solid rgba(255, 159, 10, 0.32);
      color: #ffd080;
      font-size: 0.81rem;
      line-height: 1.4;
    }

    .queue-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }

    .queue-header h2 {
      font-size: 1.35rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .queue-header p {
      font-size: 0.82rem;
      color: var(--text-secondary);
      margin-top: 2px;
    }

    .queue-list {
      display: flex;
      flex-direction: column;
      gap: 13px;
    }

    .queue-card {
      opacity: 0;
      transform: translate3d(0, 18px, 0) scale(0.97);
      animation: cardSlideUp 0.52s var(--spring-smooth) forwards;
      animation-delay: calc(var(--i, 0) * 60ms);
      padding: 18px 20px;
      border-radius: 22px;
      background: linear-gradient(180deg, rgba(255, 255, 255, 0.085) 0%, rgba(255, 255, 255, 0.04) 100%);
      border: 1px solid var(--border-glass);
      backdrop-filter: blur(22px);
      -webkit-backdrop-filter: blur(22px);
      transition: transform 0.38s var(--spring-bounce), border-color 0.3s ease;
    }

    .queue-card:hover {
      transform: translate3d(0, -2px, 0) scale(1.01);
      border-color: var(--border-highlight);
    }

    @keyframes cardSlideUp {
      to {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
      }
    }

    .queue-card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }

    .queue-title-group {
      display: flex;
      align-items: center;
      gap: 9px;
      flex-wrap: wrap;
    }

    .queue-rank {
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--text-muted);
    }

    .queue-issue {
      font-size: 1.06rem;
      font-weight: 700;
      text-transform: capitalize;
    }

    .queue-card-sub {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 16px;
      font-size: 0.82rem;
      color: var(--text-secondary);
    }

    .empty-state {
      text-align: center;
      padding: 46px 24px;
      color: var(--text-secondary);
    }

    .empty-state strong {
      display: block;
      font-size: 1.04rem;
      color: var(--text-primary);
      margin-bottom: 6px;
    }

    .floating-dock-wrap {
      position: fixed;
      left: 0;
      right: 0;
      bottom: max(18px, env(safe-area-inset-bottom));
      z-index: 30;
      display: flex;
      justify-content: center;
      pointer-events: none;
      opacity: 0;
      transform: translate3d(0, 28px, 0) scale(0.92);
      transition: opacity 0.45s var(--spring-smooth), transform 0.55s var(--spring-bounce);
    }

    .floating-dock-wrap.visible {
      opacity: 1;
      transform: translate3d(0, 0, 0) scale(1);
    }

    .floating-dock {
      pointer-events: auto;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px;
      border-radius: 999px;
      background: rgba(18, 24, 38, 0.74);
      border: 1px solid rgba(255, 255, 255, 0.16);
      backdrop-filter: blur(28px) saturate(190%);
      -webkit-backdrop-filter: blur(28px) saturate(190%);
      box-shadow:
        0 20px 44px rgba(0, 0, 0, 0.55),
        inset 0 1px 0 rgba(255, 255, 255, 0.22);
    }

    .dock-btn {
      position: relative;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border: none;
      border-radius: 999px;
      padding: 11px 20px;
      font-family: inherit;
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text-secondary);
      background: transparent;
      cursor: pointer;
      transition:
        color 0.28s ease,
        background 0.35s var(--spring-smooth),
        transform 0.38s var(--spring-bounce),
        box-shadow 0.35s ease;
    }

    .dock-btn:hover {
      color: var(--text-primary);
      transform: translateY(-1px);
    }

    .dock-btn:active {
      transform: scale(0.93);
    }

    .dock-btn.active {
      color: #fff;
      background: linear-gradient(180deg, rgba(28, 146, 255, 0.95), rgba(10, 118, 240, 0.92));
      box-shadow:
        0 8px 20px rgba(10, 132, 255, 0.45),
        inset 0 1px 0 rgba(255, 255, 255, 0.36);
    }

    .dock-count {
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.72rem;
      background: rgba(255, 255, 255, 0.16);
      color: #fff;
    }

    .toast {
      position: fixed;
      top: 18px;
      left: 50%;
      transform: translate3d(-50%, -22px, 0) scale(0.94);
      opacity: 0;
      pointer-events: none;
      z-index: 60;
      padding: 11px 18px;
      border-radius: 999px;
      background: rgba(22, 29, 44, 0.88);
      border: 1px solid rgba(255, 255, 255, 0.18);
      backdrop-filter: blur(22px);
      -webkit-backdrop-filter: blur(22px);
      font-size: 0.84rem;
      font-weight: 500;
      color: var(--text-primary);
      box-shadow: 0 14px 32px rgba(0, 0, 0, 0.45);
      transition: opacity 0.35s var(--spring-smooth), transform 0.42s var(--spring-bounce);
    }

    .toast.show {
      opacity: 1;
      transform: translate3d(-50%, 0, 0) scale(1);
    }

    .spinner {
      width: 16px;
      height: 16px;
      border: 2px solid rgba(255, 255, 255, 0.3);
      border-top-color: #fff;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }
  </style>
</head>
<body>
  <div class="ambient-bg">
    <div class="ambient-orb one"></div>
    <div class="ambient-orb two"></div>
  </div>

  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <div class="brand-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
            <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" />
            <circle cx="12" cy="12" r="3" />
          </svg>
        </div>
        <div class="brand-text">
          <h1>CivicEye Pro</h1>
          <p>Offline Multi-Hazard &amp; Privacy AI</p>
        </div>
      </div>

      <div class="status-pill" id="apiStatusPill" title="Click to re-check API connection" style="cursor: pointer;">
        <span class="status-dot" id="apiStatusDot"></span>
        <span id="apiStatusText">Connecting...</span>
      </div>
    </header>

    <main class="pages-stage">
      <section id="page-permissions" class="page active" aria-label="Permissions Setup">
        <div class="perm-wrapper">
          <div class="glass-card perm-card">
            <div class="perm-hero-badge" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z" />
                <path d="m9 12 2 2 4-4" />
              </svg>
            </div>
            <h2>Allow Location &amp; Camera</h2>
            <p class="subtitle">
              CivicEye captures live hazard photos (auto-blurring faces &amp; plates) and verifies GPS freshness within 250m.
            </p>

            <div class="perm-list">
              <div class="perm-item" id="permLocItem">
                <div class="perm-item-left">
                  <div class="perm-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                      <path d="M12 21s-6-5.33-6-10a6 6 0 1 1 12 0c0 4.67-6 10-6 10Z" />
                      <circle cx="12" cy="11" r="2.5" />
                    </svg>
                  </div>
                  <div>
                    <h3>Location Access</h3>
                    <span>Auto-fills GPS lat &amp; lon</span>
                  </div>
                </div>
                <span class="perm-state" id="permLocState">Required</span>
              </div>

              <div class="perm-item" id="permCamItem">
                <div class="perm-item-left">
                  <div class="perm-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                      <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3Z" />
                      <circle cx="12" cy="13" r="3" />
                    </svg>
                  </div>
                  <div>
                    <h3>Camera Access</h3>
                    <span>Snap hazards live on site</span>
                  </div>
                </div>
                <span class="perm-state" id="permCamState">Required</span>
              </div>
            </div>

            <div class="perm-actions">
              <button type="button" class="ios-btn ios-btn-primary" id="grantAccessBtn">
                Allow Location &amp; Camera
              </button>
              <button type="button" class="subtle-link" id="skipPermsBtn">
                Continue with manual upload &amp; coordinates
              </button>
            </div>
          </div>
        </div>
      </section>

      <section id="page-report" class="page" aria-label="Report Civic Issue">
        <div class="stack">
          <div class="glass-card">
            <div class="section-label">
              <span>1. Capture or Drop Issue Photo</span>
              <span id="mediaModeLabel">Auto-blurs faces &amp; plates</span>
            </div>

            <div class="media-stage" id="dropZone">
              <video id="cameraVideo" autoplay playsinline muted></video>
              <img id="imagePreview" alt="Selected issue preview" />

              <div class="drop-placeholder" id="dropPlaceholder">
                <div class="drop-icon">
                  <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="17 8 12 3 7 8" />
                    <line x1="12" y1="3" x2="12" y2="15" />
                  </svg>
                </div>
                <strong>Drag &amp; drop an image here</strong>
                <span>or tap anywhere in this box to choose a photo</span>
              </div>

              <div class="camera-overlay-bar" id="cameraControls" style="display: none;">
                <button type="button" class="ios-btn ios-btn-capture" id="snapPhotoBtn" title="Capture Photo" aria-label="Capture Photo"></button>
              </div>
            </div>

            <input type="file" id="fileInput" accept="image/*" hidden />

            <div class="file-pill hidden" id="fileInfoPill">
              <span id="fileNameText">photo.jpg</span>
              <span id="fileActionHint">Drop or tap preview to replace</span>
            </div>
          </div>

          <div class="glass-card">
            <div class="section-label">
              <span>2. Location, Threshold &amp; Priority Context</span>
              <span>150m smart merge</span>
            </div>

            <div class="coords-grid">
              <div class="field">
                <label for="latInput">Latitude</label>
                <input class="ios-input" id="latInput" type="number" step="any" placeholder="e.g. 12.926530" />
              </div>
              <div class="field">
                <label for="lonInput">Longitude</label>
                <input class="ios-input" id="lonInput" type="number" step="any" placeholder="e.g. 77.526663" />
              </div>
              <div class="field">
                <label for="confInput">Confidence</label>
                <input class="ios-input" id="confInput" type="number" step="0.05" min="0.05" max="0.95" value="0.25" />
              </div>
              <div class="gps-btn-wrap">
                <button type="button" class="ios-btn ios-btn-glass" id="useGpsBtn">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="3" />
                    <path d="M12 2v3M12 19v3M2 12h3M19 12h3" />
                  </svg>
                  Use My GPS
                </button>
              </div>
            </div>

            <div class="switches-grid">
              <label class="ios-switch-row" for="accessToggle">
                <div class="ios-switch-text">
                  <strong>Accessibility Blocked</strong>
                  <span>Blocks ramp, lift, or walkway</span>
                </div>
                <span class="ios-switch">
                  <input type="checkbox" id="accessToggle" />
                  <span class="ios-slider"></span>
                </span>
              </label>

              <label class="ios-switch-row" for="freshToggle">
                <div class="ios-switch-text">
                  <strong>Strict EXIF Freshness</strong>
                  <span>Reject old or GPS-mismatched photos</span>
                </div>
                <span class="ios-switch">
                  <input type="checkbox" id="freshToggle" checked />
                  <span class="ios-slider"></span>
                </span>
              </label>
            </div>
          </div>

          <div class="submit-row">
            <button type="button" class="ios-btn ios-btn-primary" id="submitReportBtn">
              Analyze &amp; Route Hazards
            </button>
          </div>

          <div class="glass-card result-card" id="resultCard" aria-live="polite">
            <div class="result-top-bar" id="resultTopBar"></div>
            <div class="tickets-stack" id="ticketsStack"></div>
          </div>
        </div>
      </section>

      <section id="page-queue" class="page" aria-label="Priority Queue">
        <div class="queue-header">
          <div>
            <h2>Live Priority Queue</h2>
            <p>Sorted by priority, accessibility block &amp; crowd count</p>
          </div>
          <button type="button" class="ios-btn ios-btn-glass" id="refreshQueueBtn" style="padding: 10px 18px; font-size: 0.85rem;">
            Refresh
          </button>
        </div>

        <div class="queue-list" id="queueList">
          <div class="glass-card empty-state">
            <strong>Loading reports...</strong>
            Fetching priority queue from backend.
          </div>
        </div>
      </section>
    </main>
  </div>

  <nav class="floating-dock-wrap" id="floatingDock" aria-label="Primary Navigation">
    <div class="floating-dock">
      <button type="button" class="dock-btn active" data-target="page-report" id="navReportBtn">
        Report Issue
      </button>
      <button type="button" class="dock-btn" data-target="page-queue" id="navQueueBtn">
        Priority Queue
        <span class="dock-count" id="queueCountBadge">0</span>
      </button>
    </div>
  </nav>

  <script>
    const CANDIDATE_BASES = (() => {
      const list = [];
      if (window.location.protocol.startsWith("http")) {
        list.push("");
      }
      list.push("http://127.0.0.1:8000", "http://localhost:8000");
      return [...new Set(list)];
    })();

    let API_BASE = CANDIDATE_BASES[0];
    let backendOnline = false;
    let reconnectTimer = null;

    const ISSUE_LABELS = {
      fire: "Fire Hazard",
      fallen_tree: "Fallen Tree",
      water_logging: "Water Logging",
      pothole: "Pothole",
      broken_streetlight: "Broken Streetlight",
      garbage: "Garbage Accumulation"
    };

    const PRIO_LABELS = {
      1: "P1 · Critical",
      2: "P2 · High",
      3: "P3 · Elevated",
      4: "P4 · Moderate",
      5: "P5 · Low",
      6: "P6 · Routine"
    };

    const pageOrder = ["page-permissions", "page-report", "page-queue"];
    let currentPage = "page-permissions";
    let selectedFile = null;
    let cameraStream = null;
    let toastTimer = null;

    const toastEl = document.getElementById("toast");
    const apiStatusDot = document.getElementById("apiStatusDot");
    const apiStatusText = document.getElementById("apiStatusText");
    const floatingDock = document.getElementById("floatingDock");

    const permLocItem = document.getElementById("permLocItem");
    const permLocState = document.getElementById("permLocState");
    const permCamItem = document.getElementById("permCamItem");
    const permCamState = document.getElementById("permCamState");
    const grantAccessBtn = document.getElementById("grantAccessBtn");
    const skipPermsBtn = document.getElementById("skipPermsBtn");

    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const cameraVideo = document.getElementById("cameraVideo");
    const cameraControls = document.getElementById("cameraControls");
    const snapPhotoBtn = document.getElementById("snapPhotoBtn");
    const imagePreview = document.getElementById("imagePreview");
    const dropPlaceholder = document.getElementById("dropPlaceholder");
    const mediaModeLabel = document.getElementById("mediaModeLabel");
    const fileInfoPill = document.getElementById("fileInfoPill");
    const fileNameText = document.getElementById("fileNameText");

    const latInput = document.getElementById("latInput");
    const lonInput = document.getElementById("lonInput");
    const confInput = document.getElementById("confInput");
    const accessToggle = document.getElementById("accessToggle");
    const freshToggle = document.getElementById("freshToggle");
    const useGpsBtn = document.getElementById("useGpsBtn");
    const submitReportBtn = document.getElementById("submitReportBtn");

    const resultCard = document.getElementById("resultCard");
    const resultTopBar = document.getElementById("resultTopBar");
    const ticketsStack = document.getElementById("ticketsStack");

    const queueList = document.getElementById("queueList");
    const queueCountBadge = document.getElementById("queueCountBadge");
    const refreshQueueBtn = document.getElementById("refreshQueueBtn");
    const navReportBtn = document.getElementById("navReportBtn");
    const navQueueBtn = document.getElementById("navQueueBtn");

    function showToast(message) {
      toastEl.textContent = message;
      toastEl.classList.add("show");
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => toastEl.classList.remove("show"), 3400);
    }

    function formatIssue(issueType) {
      if (!issueType) return "Nothing Detected";
      return ISSUE_LABELS[issueType] || issueType.replace(/_/g, " ");
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function navigateTo(targetId) {
      if (targetId === currentPage) return;

      const oldIndex = pageOrder.indexOf(currentPage);
      const newIndex = pageOrder.indexOf(targetId);
      const goingForward = newIndex > oldIndex;

      const oldEl = document.getElementById(currentPage);
      const newEl = document.getElementById(targetId);

      newEl.classList.remove("exit-left", "exit-right", "active");
      newEl.style.transition = "none";
      newEl.style.transform = goingForward
        ? "translate3d(42px, 0, 0) scale(0.965)"
        : "translate3d(-42px, 0, 0) scale(0.965)";
      newEl.style.opacity = "0";
      newEl.style.filter = "blur(6px)";

      void newEl.offsetWidth;

      newEl.style.transition = "";
      newEl.style.transform = "";
      newEl.style.opacity = "";
      newEl.style.filter = "";

      oldEl.classList.remove("active");
      oldEl.classList.add(goingForward ? "exit-left" : "exit-right");
      newEl.classList.add("active");

      currentPage = targetId;

      if (targetId !== "page-permissions") {
        floatingDock.classList.add("visible");
      }

      document.querySelectorAll(".dock-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.target === targetId);
      });

      if (targetId === "page-queue") {
        fetchReports();
      }
    }

    async function probeBase(base) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 2500);
      try {
        const res = await fetch(`${base}/health`, {
          signal: controller.signal,
          cache: "no-store"
        });
        if (!res.ok) return false;
        const data = await res.json();
        return data && data.status === "ok";
      } catch {
        return false;
      } finally {
        clearTimeout(timer);
      }
    }

    async function checkBackend() {
      for (const base of CANDIDATE_BASES) {
        if (await probeBase(base)) {
          API_BASE = base;
          const wasOffline = !backendOnline;
          backendOnline = true;
          apiStatusDot.classList.add("online");
          apiStatusText.textContent = "API Online";
          if (wasOffline) {
            fetchReports();
          }
          return true;
        }
      }

      backendOnline = false;
      apiStatusDot.classList.remove("online");
      apiStatusText.textContent = "API Offline (:8000)";
      return false;
    }

    function startBackendMonitor() {
      checkBackend();
      clearInterval(reconnectTimer);
      reconnectTimer = setInterval(() => {
        if (!backendOnline) {
          checkBackend();
        }
      }, 3000);
    }

    function requestLocation() {
      return new Promise((resolve) => {
        if (!navigator.geolocation) {
          permLocItem.classList.add("denied");
          permLocState.textContent = "Unavailable";
          resolve(false);
          return;
        }
        navigator.geolocation.getCurrentPosition(
          (pos) => {
            latInput.value = pos.coords.latitude.toFixed(6);
            lonInput.value = pos.coords.longitude.toFixed(6);
            permLocItem.classList.remove("denied");
            permLocItem.classList.add("granted");
            permLocState.textContent = "Allowed";
            resolve(true);
          },
          () => {
            permLocItem.classList.add("denied");
            permLocState.textContent = "Blocked";
            resolve(false);
          },
          { enableHighAccuracy: true, timeout: 10000 }
        );
      });
    }

    async function requestCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        permCamItem.classList.add("denied");
        permCamState.textContent = "Unavailable";
        return false;
      }
      try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" } },
          audio: false
        });
        cameraVideo.srcObject = cameraStream;
        showLiveCamera();
        permCamItem.classList.remove("denied");
        permCamItem.classList.add("granted");
        permCamState.textContent = "Allowed";
        return true;
      } catch {
        permCamItem.classList.add("denied");
        permCamState.textContent = "Blocked";
        return false;
      }
    }

    function showLiveCamera() {
      if (!cameraStream || selectedFile) return;
      cameraVideo.classList.add("visible");
      cameraControls.style.display = "flex";
      dropPlaceholder.classList.add("hidden");
      imagePreview.classList.remove("visible");
      dropZone.classList.add("has-media");
      mediaModeLabel.textContent = "Live Camera · Auto-blurs faces & plates";
    }

    grantAccessBtn.addEventListener("click", async () => {
      grantAccessBtn.disabled = true;
      grantAccessBtn.innerHTML = '<span class="spinner"></span> Requesting Access...';

      const [locOk, camOk] = await Promise.all([requestLocation(), requestCamera()]);

      grantAccessBtn.disabled = false;
      grantAccessBtn.textContent = "Allow Location & Camera";

      if (locOk && camOk) {
        showToast("Location & Camera enabled");
      } else if (locOk || camOk) {
        showToast("Partial access granted — manual fallback ready");
      } else {
        showToast("Permissions blocked — using manual upload & GPS inputs");
      }

      setTimeout(() => navigateTo("page-report"), 380);
    });

    skipPermsBtn.addEventListener("click", () => {
      navigateTo("page-report");
    });

    snapPhotoBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!cameraVideo.videoWidth) return;

      const canvas = document.createElement("canvas");
      canvas.width = cameraVideo.videoWidth;
      canvas.height = cameraVideo.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);

      canvas.toBlob((blob) => {
        if (!blob) return;
        const file = new File([blob], `civiceye_${Date.now()}.jpg`, { type: "image/jpeg" });
        setSelectedFile(file);
        showToast("Photo captured");
      }, "image/jpeg", 0.92);
    });

    function setSelectedFile(file) {
      if (!file || !file.type.startsWith("image/")) {
        showToast("Please select a valid image file");
        return;
      }
      selectedFile = file;

      const reader = new FileReader();
      reader.onload = (ev) => {
        imagePreview.src = ev.target.result;
        imagePreview.classList.add("visible");
        cameraVideo.classList.remove("visible");
        cameraControls.style.display = "none";
        dropPlaceholder.classList.add("hidden");
        dropZone.classList.add("has-media");
        fileInfoPill.classList.remove("hidden");
        fileNameText.textContent = `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
        mediaModeLabel.textContent = "Image Ready";
      };
      reader.readAsDataURL(file);
    }

    dropZone.addEventListener("click", () => {
      fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        setSelectedFile(e.target.files[0]);
      }
    });

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("dragover");
    });

    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        setSelectedFile(e.dataTransfer.files[0]);
      }
    });

    useGpsBtn.addEventListener("click", async () => {
      useGpsBtn.disabled = true;
      const ok = await requestLocation();
      useGpsBtn.disabled = false;
      showToast(ok ? "GPS coordinates updated" : "Could not read GPS — enter lat/lon manually");
    });

    submitReportBtn.addEventListener("click", async () => {
      const lat = parseFloat(latInput.value);
      const lon = parseFloat(lonInput.value);
      const conf = Math.min(0.95, Math.max(0.05, parseFloat(confInput.value) || 0.25));

      if (!selectedFile) {
        showToast("Capture or drop an issue photo first");
        return;
      }
      if (Number.isNaN(lat) || Number.isNaN(lon)) {
        showToast("Tap 'Use My GPS' or enter valid lat & lon");
        return;
      }

      submitReportBtn.disabled = true;
      submitReportBtn.innerHTML = '<span class="spinner"></span> Analyzing Hazards...';

      const formData = new FormData();
      formData.append("lat", String(lat));
      formData.append("lon", String(lon));
      formData.append("conf", String(conf));
      formData.append("accessibility_blocked", String(accessToggle.checked));
      formData.append("strict_freshness", String(freshToggle.checked));
      formData.append("image", selectedFile);

      try {
        const res = await fetch(`${API_BASE}/report`, {
          method: "POST",
          body: formData
        });
        const data = await res.json();

        if (!res.ok) {
          renderRejected(data.detail || "Photo freshness check failed.");
          showToast("Photo rejected by freshness check");
          return;
        }

        renderResult(data, conf);
        fetchReports();

        if (!data.detected) {
          showToast("Nothing detected above threshold");
        } else {
          showToast(`${data.tickets_created} hazard ticket(s) processed`);
        }
      } catch (err) {
        backendOnline = false;
        apiStatusDot.classList.remove("online");
        apiStatusText.textContent = "API Offline (:8000)";
        checkBackend();
        showToast("Backend unreachable — run main.py on port 8000");
      } finally {
        submitReportBtn.disabled = false;
        submitReportBtn.textContent = "Analyze & Route Hazards";
      }
    });

    function animateResultCard() {
      resultCard.classList.remove("show");
      void resultCard.offsetWidth;
      resultCard.classList.add("show");
    }

    function renderRejected(reason) {
      resultTopBar.innerHTML = `
        <span class="badge badge-reject">Rejected · EXIF Freshness</span>
        <span class="privacy-strip">Strict freshness enabled</span>
      `;
      ticketsStack.innerHTML = `
        <div class="ticket-card" style="--i:0">
          <div class="result-header">
            <div class="issue-title">Photo Verification Failed</div>
            <span class="prio-pill prio-none">Not Queued</span>
          </div>
          <div class="alert-banner">${escapeHtml(reason)}</div>
        </div>
      `;
      animateResultCard();
    }

    function renderResult(data, usedConf) {
      const priv = data.privacy || { faces_blurred: 0, plates_blurred: 0 };
      const privacyPill = `<span class="privacy-strip">Privacy: ${priv.faces_blurred} face(s) · ${priv.plates_blurred} plate(s) blurred</span>`;

      if (!data.detected || !data.tickets || !data.tickets.length) {
        resultTopBar.innerHTML = `
          <span class="badge badge-none">Nothing Detected</span>
          ${privacyPill}
        `;
        ticketsStack.innerHTML = `
          <div class="ticket-card" style="--i:0">
            <div class="result-header">
              <div>
                <div class="issue-title">Nothing Detected</div>
                <div class="badges-row">
                  <span class="badge badge-none">Not added to priority queue</span>
                </div>
              </div>
              <span class="prio-pill prio-none">No Issue</span>
            </div>
            <div class="result-meta">
              <div class="meta-box">
                <small>Status</small>
                <strong>${escapeHtml(data.message || "Below threshold")}</strong>
              </div>
              <div class="meta-box">
                <small>Threshold Used</small>
                <strong>${Math.round(usedConf * 100)}%</strong>
              </div>
              <div class="meta-box">
                <small>Freshness</small>
                <strong>${escapeHtml((data.freshness && data.freshness.note) || "Checked")}</strong>
              </div>
            </div>
          </div>
        `;
        animateResultCard();
        return;
      }

      resultTopBar.innerHTML = `
        <span class="badge badge-new">${data.tickets_created} Hazard Ticket(s)</span>
        ${privacyPill}
      `;

      ticketsStack.innerHTML = data.tickets.map((t, idx) => {
        const r = t.report;
        const isBoosted = r.priority < r.base_priority;
        const prioText = PRIO_LABELS[r.priority] || `P${r.priority}`;

        const badges = [];
        if (t.duplicate_merged) {
          badges.push(`<span class="badge badge-dup">Merged · ${t.distance_meters}m away</span>`);
        } else {
          badges.push(`<span class="badge badge-new">New Ticket</span>`);
        }
        if (isBoosted) {
          badges.push(`<span class="badge badge-boost">Smart Boosted P${r.base_priority} → P${r.priority}</span>`);
        }
        if (r.accessibility_blocked) {
          badges.push(`<span class="badge badge-access">Accessibility Boost</span>`);
        }
        if (t.time_boost_reason) {
          badges.push(`<span class="badge badge-dup">${escapeHtml(t.time_boost_reason)}</span>`);
        }

        return `
          <div class="ticket-card" style="--i:${idx}">
            <div class="result-header">
              <div>
                <div class="issue-title">${escapeHtml(formatIssue(r.issue_type))}</div>
                <div class="badges-row">${badges.join("")}</div>
              </div>
              <span class="prio-pill prio-${r.priority}">${prioText}</span>
            </div>

            <div class="result-meta">
              <div class="meta-box">
                <small>Assigned Authority</small>
                <strong>${escapeHtml(r.authority)}</strong>
              </div>
              <div class="meta-box">
                <small>Confidence</small>
                <strong>${(r.confidence * 100).toFixed(1)}%</strong>
              </div>
              <div class="meta-box">
                <small>Estimated Fix</small>
                <strong>${escapeHtml(t.estimated_fix_text || `~${r.estimated_fix_hours}h`)}</strong>
              </div>
              <div class="meta-box">
                <small>Crowd Reports</small>
                <strong>${r.report_count} (#${escapeHtml(r.id)})</strong>
              </div>
            </div>

            ${t.predictive_alert ? `<div class="alert-banner">${escapeHtml(t.predictive_alert)}</div>` : ""}
          </div>
        `;
      }).join("");

      animateResultCard();
    }

    async function fetchReports() {
      try {
        const res = await fetch(`${API_BASE}/reports`);
        if (!res.ok) throw new Error("Failed");
        const reports = await res.json();
        queueCountBadge.textContent = String(reports.length);
        renderQueue(reports);
      } catch {
        queueList.innerHTML = `
          <div class="glass-card empty-state">
            <strong>Cannot reach backend</strong>
            Start uvicorn on port 8000 to view the live priority queue.
          </div>
        `;
      }
    }

    function renderQueue(reports) {
      if (!reports.length) {
        queueList.innerHTML = `
          <div class="glass-card empty-state">
            <strong>No confirmed tickets yet</strong>
            Submit an image on the Report tab to populate the priority queue.
          </div>
        `;
        return;
      }

      queueList.innerHTML = reports.map((r, idx) => {
        const isBoosted = r.priority < r.base_priority;
        const prioText = PRIO_LABELS[r.priority] || `P${r.priority}`;
        const confText = `${(r.confidence * 100).toFixed(0)}% conf`;

        return `
          <article class="queue-card" style="--i: ${idx}">
            <div class="queue-card-top">
              <div class="queue-title-group">
                <span class="queue-rank">#${idx + 1}</span>
                <span class="queue-issue">${escapeHtml(formatIssue(r.issue_type))}</span>
                ${r.accessibility_blocked ? `<span class="badge badge-access">Accessibility</span>` : ""}
                ${isBoosted ? `<span class="badge badge-boost">Boosted P${r.base_priority}→P${r.priority}</span>` : ""}
              </div>
              <span class="prio-pill prio-${r.priority}">${prioText}</span>
            </div>
            <div class="queue-card-sub">
              <span><strong>Authority:</strong> ${escapeHtml(r.authority)}</span>
              <span><strong>Est. Fix:</strong> ~${r.estimated_fix_hours}h</span>
              <span><strong>Reports:</strong> ${r.report_count}</span>
              <span><strong>GPS:</strong> ${Number(r.lat).toFixed(4)}, ${Number(r.lon).toFixed(4)}</span>
              <span><strong>AI:</strong> ${confText}</span>
            </div>
            ${r.predictive_alert ? `<div class="alert-banner">${escapeHtml(r.predictive_alert)}</div>` : ""}
          </article>
        `;
      }).join("");
    }

    navReportBtn.addEventListener("click", () => navigateTo("page-report"));
    navQueueBtn.addEventListener("click", () => navigateTo("page-queue"));
    refreshQueueBtn.addEventListener("click", async () => {
      refreshQueueBtn.disabled = true;
      await fetchReports();
      refreshQueueBtn.disabled = false;
      showToast("Priority queue refreshed");
    });

    document.getElementById("apiStatusPill").addEventListener("click", () => {
      apiStatusText.textContent = "Checking...";
      checkBackend();
    });

    startBackendMonitor();
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
if __name__ == "__main__":
    import webbrowser
    import uvicorn

    webbrowser.open("http://127.0.0.1:8000")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)