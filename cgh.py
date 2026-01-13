import cv2
import numpy as np
import xml.etree.ElementTree as ET

IMG_PATH = "C:/Users/vnakka/Downloads/TemplMatch/GrayscaleDatasets/Dataset PID/0.png"
TEMPLATE_PATH = "C:/Users/vnakka/Downloads/TemplMatch/valve_template.png"
GRAPHML_PATH = "C:/Users/vnakka/Downloads/TemplMatch/GrayscaleDatasets/Dataset PID/0.graphml"

# Scales chosen from valve size range (50–115 px vs 65 px template)
SCALES = [0.7, 0.85, 1.0, 1.25, 1.5, 1.75]
ROTATIONS = [0, 90, 180, 270]
THRESHOLD = 0.55
IOU_THRESHOLD = 0.5

# ===== NORMALIZE =====
def normalize(img):
    return cv2.equalizeHist(img)

# ===== IoU =====
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interArea = max(0, xB-xA) * max(0, yB-yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    return interArea / float(boxAArea + boxBArea - interArea) if (boxAArea+boxBArea-interArea)>0 else 0

# ===== PARSE GRAPHML =====
def parse_graphml_valves(graphml_path):
    boxes = []
    tree = ET.parse(graphml_path)
    root = tree.getroot()
    ns = {}
    if root.tag.startswith("{"):
        uri = root.tag.split("}")[0].strip("{")
        ns = {"g": uri}
    nodes = root.findall(".//g:node", ns) if ns else root.findall(".//node")
    for node in nodes:
        label, coords = None, {}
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
    return boxes

# ===== DETECTION =====
img_gray = cv2.imread(IMG_PATH, cv2.IMREAD_GRAYSCALE)
template_gray = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)

img_norm = normalize(img_gray)
template_norm = normalize(template_gray)
pred_boxes, pred_scores = [], []
for scale in SCALES:
    w, h = int(template_norm.shape[1]*scale), int(template_norm.shape[0]*scale)
    resized_template = cv2.resize(template_norm, (w,h), interpolation=cv2.INTER_AREA)

    for angle in ROTATIONS:
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        rotated_template = cv2.warpAffine(resized_template, M, (w, h))

        res = cv2.matchTemplate(img_norm, rotated_template, cv2.TM_CCOEFF_NORMED)
        loc = np.where(res >= THRESHOLD)

        for pt in zip(*loc[::-1]):  # x, y
            pred_boxes.append([pt[0], pt[1], w, h])
            pred_scores.append(res[pt[1], pt[0]])

print(f"Total predicted boxes: {len(pred_boxes)}")

# ===== EVALUATION =====
gt_boxes = parse_graphml_valves(GRAPHML_PATH)
TP, FP, FN = 0, 0, 0
matched_gt = set()

for pb in pred_boxes:
    found = False
    for i, gt in enumerate(gt_boxes):
        if i in matched_gt: 
            continue
        if iou(pb, gt) >= IOU_THRESHOLD:
            TP += 1
            matched_gt.add(i)
            found = True
            break
    if not found:
        FP += 1

FN = len(gt_boxes) - len(matched_gt)

print("=== Confusion Counts for Image ===")
print(f"True Positives (TP): {TP}")
print(f"False Positives (FP): {FP}")
print(f"False Negatives (FN): {FN}")
