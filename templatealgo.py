import json
import cv2
import numpy as np
import xml.etree.ElementTree as ET

# ===== CONFIG =====
JSON_PATH = "C:/Users/vnakka/Downloads/TemplMatch/results_valve.json"
TEMPLATE_PATH = "C:/Users/vnakka/Downloads/TemplMatch/valve_template.png"
SCALES = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
THRESHOLD = 0.6
IOU_THRESHOLD = 0.5
NMS_IOU_THRESH = 0.9

# ===== HELPER FUNCTIONS =====
def parse_graphml_valves(graphml_path):
    """Extract valve bounding boxes [x, y, w, h] from GraphML"""
    boxes = []
    try:
        tree = ET.parse(graphml_path)
        root = tree.getroot()
        ns = {}
        if root.tag.startswith("{"):
            uri = root.tag.split("}")[0].strip("{")
            ns = {"g": uri}
        nodes = root.findall(".//g:node", ns) if ns else root.findall(".//node")

        for node in nodes:
            label = None
            coords = {}
            for data_elem in node.findall("g:data", ns) if ns else node.findall("data"):
                key = data_elem.attrib.get("key")
                text = data_elem.text.strip() if data_elem.text else ""
                if key == "d0":
                    label = text.lower()
                else:
                    try:
                        coords[key] = float(text)
                    except:
                        continue
            if label == "valve" and all(k in coords for k in ["d5","d6","d7","d8"]):
                x1, y1, x2, y2 = coords["d5"], coords["d6"], coords["d7"], coords["d8"]
                boxes.append([int(x1), int(y1), int(x2-x1), int(y2-y1)])
    except Exception as e:
        print(f"Error parsing {graphml_path}: {e}")
    return boxes

def iou(boxA, boxB):
    """Compute Intersection over Union"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2]*boxA[3]
    boxBArea = boxB[2]*boxB[3]
    return interArea / float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 0

def non_max_suppression(boxes, scores, iou_thresh=0.3):
    """Remove overlapping boxes using NMS"""
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1, y1 = boxes[:,0], boxes[:,1]
    x2, y2 = boxes[:,0]+boxes[:,2], boxes[:,1]+boxes[:,3]
    areas = boxes[:,2]*boxes[:,3]
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w, h = np.maximum(0, xx2-xx1), np.maximum(0, yy2-yy1)
        inter = w * h
        iou_vals = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou_vals <= iou_thresh)[0]+1]
    return boxes[keep].tolist()

# ===== LOAD DATA =====
with open(JSON_PATH, "r") as f:
    data = json.load(f)

# ===== PICK FIRST IMAGE =====
img_path, info = next(iter(data.items()))
if "valve" not in info["labels"] or info["labels"]["valve"] == 0:
    print("No valves in this image")
else:
    # Load image and ground truth
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    gt_boxes = parse_graphml_valves(info["graphml"])
    print(f"Image: {img_path}")
    print(f"Ground truth boxes: {gt_boxes}")

    # Load template
    template = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    template_h, template_w = template.shape

    pred_boxes, pred_scores = [], []

    # ===== MULTI-SCALE TEMPLATE MATCHING =====
    for scale in SCALES:
        w, h = int(template_w*scale), int(template_h*scale)
        resized_template = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(img, resized_template, cv2.TM_CCOEFF_NORMED)
        loc = np.where(res >= THRESHOLD)
        for pt in zip(*loc[::-1]):
            pred_boxes.append([pt[0], pt[1], w, h])
            pred_scores.append(res[pt[1], pt[0]])

    print("Predicted boxes before NMS:", pred_boxes[:5])

    # ===== APPLY NMS =====
    final_boxes = non_max_suppression(pred_boxes, pred_scores, iou_thresh=NMS_IOU_THRESH)
    print("Predicted boxes after NMS:", final_boxes)

    # ===== COMPUTE TP, FP, FN =====
    TP, FP, FN = 0, 0, 0
    matched_gt = set()
    for pb in final_boxes:
        found_match = False
        for i, gt in enumerate(gt_boxes):
            if i in matched_gt:
                continue
            if iou(pb, gt) >= IOU_THRESHOLD:
                TP += 1
                matched_gt.add(i)
                found_match = True
                break
        if not found_match:
            FP += 1
    FN = len(gt_boxes) - len(matched_gt)

    print(f"Confusion counts:")
    print(f"TP = {TP}, FP = {FP}, FN = {FN}")
