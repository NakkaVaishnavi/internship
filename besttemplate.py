import os
import xml.etree.ElementTree as ET
import pandas as pd

# Paths
DATASET_DIRS = [
    r"C:\Users\vnakka\Downloads\TemplMatch\Complete\Dataset PID",
    r"C:\Users\vnakka\Downloads\TemplMatch\Complete\PID2Graph OPEN100",
    r"C:\Users\vnakka\Downloads\TemplMatch\Complete\PID2Graph Synthetic"
]

def extract_valve_sizes(graphml_path):
    """Extract width/height of all valves from a .graphml file."""
    sizes = []
    try:
        tree = ET.parse(graphml_path)
        root = tree.getroot()
        ns = {"g": "http://graphml.graphdrawing.org/xmlns"}  # namespace

        for node in root.findall(".//g:node", ns):
            label = None
            coords = {}

            for data in node.findall("g:data", ns):
                key = data.attrib.get("key")
                text = data.text.strip() if data.text else ""

                if key == "d0":  # label
                    label = text
                elif text.replace(".", "", 1).isdigit():  # numeric coords
                    coords[key] = float(text)

            # Only process valves
            if label == "valve" and len(coords) >= 4:
                # assume order: d1=x1, d2=y1, d3=x2, d4=y2
                x1, y1, x2, y2 = list(coords.values())[:4]
                width = abs(x2 - x1)
                height = abs(y2 - y1)
                area = width * height
                sizes.append((graphml_path, width, height, area))

    except Exception as e:
        print(f"Error parsing {graphml_path}: {e}")
    return sizes


def collect_valve_sizes(dataset_dirs):
    all_sizes = []
    for folder in dataset_dirs:
        for file in os.listdir(folder):
            if file.lower().endswith(".graphml"):
                graphml_path = os.path.join(folder, file)
                sizes = extract_valve_sizes(graphml_path)
                all_sizes.extend(sizes)
    return all_sizes



if __name__ == "__main__":
    valve_sizes = collect_valve_sizes(DATASET_DIRS)

    # Convert to DataFrame for easy analysis
    df = pd.DataFrame(valve_sizes, columns=["graphml", "width", "height", "area"])
    df.to_csv(r"C:\Users\vnakka\Downloads\TemplMatch\valve_sizes.csv", index=False)

    print(f"Extracted {len(df)} valve bounding boxes")
    print(df.describe())  # quick statistics
