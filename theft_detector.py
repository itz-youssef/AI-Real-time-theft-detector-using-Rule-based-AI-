import cv2
import math
from ultralytics import YOLO

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CONF_THRESHOLD   = 0.35
TARGET_CLASSES   = {39: "Bottle", 67: "Phone", 64: "Mouse"}

GRACE_FRAMES     = 20   # 🔥 increased for stability
SUSPICIOUS_LIMIT = 60
THEFT_FRAMES     = 20
ALERT_DURATION   = 90

RETURN_IOU_THRESHOLD = 0.3
DIST_THRESHOLD       = 150

MIN_AREA             = 1500
CLEAR_FRAMES         = 10   # 🔥 NEW (alarm stability)

# ─────────────────────────────────────────────

model = YOLO("yolov8n.pt")
cap   = cv2.VideoCapture("http://192.168.x.x:4747/video")

trackers      = {}
last_known    = {}
alert_counter = 0
clear_counter = 0


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def boxes_overlap(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def compute_iou(a, b):
    ix1 = max(a[0], b[0]);  iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]);  iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area_a + area_b - inter)


def center_distance(a, b):
    ax = (a[0] + a[2]) / 2
    ay = (a[1] + a[3]) / 2
    bx = (b[0] + b[2]) / 2
    by = (b[1] + b[3]) / 2
    return math.sqrt((ax - bx)**2 + (ay - by)**2)


def filter_duplicate_boxes(detections):
    if len(detections) <= 1:
        return detections

    filtered = []

    for i, (cid1, box1, id1) in enumerate(detections):
        keep = True

        for j, (cid2, box2, id2) in enumerate(detections):
            if i == j or cid1 != cid2:
                continue

            iou = compute_iou(box1, box2)

            if iou > 0.6:
                area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
                area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])

                if area1 < area2:
                    keep = False
                    break

        if keep:
            filtered.append((cid1, box1, id1))

    return filtered


def find_matching_ghost(new_bbox, new_class_id):
    best_tid = None
    best_score = 999999

    for tid, state in trackers.items():
        if state["class"] != new_class_id:
            continue
        if state["absent"] == 0:
            continue

        ghost = last_known.get(tid)
        if ghost is None:
            continue

        iou  = compute_iou(new_bbox, ghost)
        dist = center_distance(new_bbox, ghost)

        if iou > RETURN_IOU_THRESHOLD or dist < DIST_THRESHOLD:
            if dist < best_score:
                best_score = dist
                best_tid = tid

    return best_tid


# ─────────────────────────────────────────────
print("Smart Security Feed running — press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        conf=CONF_THRESHOLD,
        imgsz=480,
        verbose=False
    )[0]

    person_boxes = []
    seen_target_ids = {}

    # ── 1. RAW DETECTIONS ─────────────────────
    raw_detections = []

    for box in results.boxes:
        if box.id is None:
            continue

        class_id = int(box.cls[0])
        yolo_id  = int(box.id[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        bbox = (x1, y1, x2, y2)

        area = (x2 - x1) * (y2 - y1)
        if area < MIN_AREA:
            continue

        raw_detections.append((class_id, bbox, yolo_id))

    # ── 2. REMOVE DUPLICATES ─────────────────
    clean_detections = filter_duplicate_boxes(raw_detections)

    # ── 3. PROCESS DETECTIONS ─────────────────
    for class_id, bbox, yolo_id in clean_detections:
        x1, y1, x2, y2 = bbox

        if class_id == 0:
            person_boxes.append(bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 100, 0), 2)
            cv2.putText(frame, "Person", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2)

        elif class_id in TARGET_CLASSES:

            ghost_tid = find_matching_ghost(bbox, class_id)

            if ghost_tid is not None:
                use_tid = ghost_tid

                trackers[ghost_tid]["absent"] = 0
                trackers[ghost_tid]["stolen"] = False
                last_known[use_tid] = bbox

                label = TARGET_CLASSES[class_id]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"{label} RETURNED",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            else:
                use_tid = yolo_id
                last_known[use_tid] = bbox

                label = TARGET_CLASSES[class_id]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(frame, f"{label}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

            seen_target_ids[use_tid] = (class_id, bbox)

    # ── 4. REGISTER ───────────────────────────
    for tid, (cid, _) in seen_target_ids.items():
        if tid not in trackers:
            trackers[tid] = {"class": cid, "absent": 0, "stolen": False}

    # ── 5. UPDATE STATES ──────────────────────
    theft_this_frame = False

    for tid in list(trackers.keys()):
        state = trackers[tid]

        if tid in seen_target_ids:
            state["absent"] = 0
        else:
            state["absent"] += 1
            ghost = last_known.get(tid)

            if ghost and state["absent"] > GRACE_FRAMES:
                covered = any(boxes_overlap(p, ghost) for p in person_boxes)

                if not state["stolen"] and not covered and state["absent"] > GRACE_FRAMES + THEFT_FRAMES:
                    state["stolen"] = True
                    theft_this_frame = True

                elif not state["stolen"] and covered and state["absent"] >= GRACE_FRAMES + SUSPICIOUS_LIMIT:
                    state["stolen"] = True
                    theft_this_frame = True

    # ── 6. ALERT CONTROL (FIXED) ──────────────
    any_stolen = any(state["stolen"] for state in trackers.values())

    if theft_this_frame:
        alert_counter = ALERT_DURATION

    if not any_stolen:
        clear_counter += 1
    else:
        clear_counter = 0

    if clear_counter > CLEAR_FRAMES:
        alert_counter = 0

    if alert_counter > 0:
        cv2.putText(frame, "!! THEFT DETECTED !!",
                    (40, 55), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 255), 3)
        alert_counter -= 1

    # ── 7. DISPLAY ────────────────────────────
    cv2.imshow("Smart Security Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()