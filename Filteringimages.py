import os
import json
import xml.etree.ElementTree as ET
from collections import Counter

# Paths you gave
DATASET_DIRS = [
    r"C:/Users/vnakka/Downloads/TemplMatch/GrayscaleDatasets/Dataset PID",
    r"C:/Users/vnakka/Downloads/TemplMatch/GrayscaleDatasets/PID2Graph OPEN100",
    r"C:/Users/vnakka/Downloads/TemplMatch/GrayscaleDatasets/PID2Graph Synthetic"
]

OUTPUT_JSON = r"C:/Users/vnakka/Downloads/TemplMatch/results_valve.json"

def parse_graphml(graphml_path):
    """Parse a .graphml file and return label counts (only d0 values)."""
    try:
        tree = ET.parse(graphml_path)
        root = tree.getroot()
        ns = {"g": "http://graphml.graphdrawing.org/xmlns"}  # namespace

        labels = []
        for node in root.findall(".//g:node", ns):
            for data in node.findall("g:data", ns):
                if data.attrib.get("key") == "d0":  # only label field
                    label = data.text.strip()
                    if label:
                        labels.append(label)
        return Counter(labels)

    except Exception as e:
        print(f"Error parsing {graphml_path}: {e}")
        return Counter()

def build_dataset_dict(dataset_dirs):
    dataset_dict = {}

    for folder in dataset_dirs:
        for file in os.listdir(folder):
            if file.lower().endswith((".jpg", ".png", ".jpeg")):
                image_path = os.path.join(folder, file)
                graphml_path = os.path.splitext(image_path)[0] + ".graphml"

                if os.path.exists(graphml_path):
                    label_counts = parse_graphml(graphml_path)

                    # ✅ Keep only images that contain "valve"
                    if "valve" in label_counts:
                        dataset_dict[image_path] = {
                            "graphml": graphml_path,
                            "labels": dict(label_counts)
                        }
                else:
                    print(f"No graphml found for {image_path}")

    return dataset_dict


if __name__ == "__main__":
    results = build_dataset_dict(DATASET_DIRS)

    # Save results to JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"Results saved to {OUTPUT_JSON}")
