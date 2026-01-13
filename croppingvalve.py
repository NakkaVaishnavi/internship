import json
import xml.etree.ElementTree as ET
import cv2
import os

# ===== CONFIG =====
JSON_PATH = r"C:\Users\vnakka\Downloads\TemplMatch\results_valve.json"
OUTPUT_TEMPLATE = r"C:\Users\vnakka\Downloads\TemplMatch\valve_template.png"
TARGET_SIZE = (65, 65)

# ===== FUNCTIONS =====
def parse_graphml_for_valves(graphml_path):
    """Return all valve nodes as (x, y, w, h) using d5-d8 coordinates"""
    tree = ET.parse(graphml_path)
    root = tree.getroot()

    # Detect namespace
    ns = {}
    if root.tag.startswith("{"):
        uri = root.tag.split("}")[0].strip("{")
        ns = {"g": uri}

    nodes = root.findall(".//g:node", ns) if ns else root.findall(".//node")
    valves = []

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
        if label == "valve":
            if all(k in coords for k in ["d5", "d6", "d7", "d8"]):
                x1, y1, x2, y2 = coords["d5"], coords["d6"], coords["d7"], coords["d8"]
                w, h = x2 - x1, y2 - y1
                valves.append((int(x1), int(y1), int(w), int(h)))
    return valves

# ===== MAIN =====
with open(JSON_PATH, "r") as f:
    data = json.load(f)

best_valve = None
best_score = float("inf")

# Traverse all images containing valves
for img_path, info in data.items():
    if "valve" not in info.get("labels", {}) or info["labels"]["valve"] == 0:
        continue

    graphml_path = info["graphml"]
    if not os.path.exists(graphml_path):
        print(f"GraphML file not found: {graphml_path}")
        continue

    valves = parse_graphml_for_valves(graphml_path)

    for x, y, w, h in valves:
        score = abs(w - TARGET_SIZE[0]) + abs(h - TARGET_SIZE[1])
        if score < best_score:
            best_score = score
            best_valve = (img_path, x, y, w, h)

# Crop and save template
if best_valve:
    img_path, x, y, w, h = best_valve
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    valve_crop = img[y:y+h, x:x+w]
    valve_resized = cv2.resize(valve_crop, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(OUTPUT_TEMPLATE, valve_resized)
    print(f"Valve template saved at {OUTPUT_TEMPLATE}")
else:
    print("No valves found in dataset.")
