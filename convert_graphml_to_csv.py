import pandas as pd
import glob
import os
import networkx as nx
import os
import pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path

# 🔧 Configure your root folder
ROOT = Path(r"C:\Users\vnakka\Downloads\projInt\Complete")

# Each dataset folder
DATASETS = {
    "DatasetPID": ROOT / "Dataset PID",
    "OPEN100": ROOT / "PID2Graph OPEN100",
    "Synthetic": ROOT / "PID2Graph Synthetic",
}

# Folder to save CSV outputs
OUTPUT_DIR = ROOT / "converted_csv"
OUTPUT_DIR.mkdir(exist_ok=True)


def extract_bboxes_from_graphml(graphml_path):
    """Extract xmin, ymin, xmax, ymax, label from .graphml file (supports d1–d8 keys)."""
    tree = ET.parse(graphml_path)
    root = tree.getroot()

    # Define GraphML namespace
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    records = []

    for node in root.findall(".//g:node", ns):
        data = {d.attrib["key"]: d.text for d in node.findall("g:data", ns)}

        label = data.get("d0", "unknown")

        # Prefer double keys (d1–d4); fall back to long keys (d5–d8)
        xmin = float(data.get("d1", data.get("d5", 0)))
        ymin = float(data.get("d2", data.get("d6", 0)))
        xmax = float(data.get("d3", data.get("d7", 0)))
        ymax = float(data.get("d4", data.get("d8", 0)))

        # Skip if all zeros (invalid node)
        if xmin == ymin == xmax == ymax == 0:
            continue

        records.append([xmin, ymin, xmax, ymax, label])

    return records


def convert_dataset(dataset_name, dataset_path):
    print(f"\n📂 Converting {dataset_name} ...")
    rows = []
    for file in os.listdir(dataset_path):
        if not file.endswith(".graphml"):
            continue
        graphml_path = dataset_path / file
        image_name = os.path.splitext(file)[0] + ".png"

        boxes = extract_bboxes_from_graphml(graphml_path)
        for xmin, ymin, xmax, ymax, label in boxes:
            rows.append([image_name, xmin, ymin, xmax, ymax, label])

    df = pd.DataFrame(rows, columns=["image", "xmin", "ymin", "xmax", "ymax", "label"])
    csv_path = OUTPUT_DIR / f"{dataset_name}_annotations.csv"
    df.to_csv(csv_path, index=False)
    print(f"✅ Saved {len(df)} records to {csv_path}")


# Run for all datasets
for name, path in DATASETS.items():
    convert_dataset(name, path)

print("\n🎉 Conversion complete for all datasets!")

base_paths = [
    r"C:\Users\vnakka\Downloads\projInt\Complete\Dataset PID",
    r"C:\Users\vnakka\Downloads\projInt\Complete\PID2Graph OPEN100",
    r"C:\Users\vnakka\Downloads\projInt\Complete\PID2Graph Synthetic"
]

dfs = []

for base in base_paths:
    graphml_files = glob.glob(os.path.join(base, "*.graphml"))
    for f in graphml_files:
        G = nx.read_graphml(f)
        # Convert nodes to DataFrame (or edges depending on what you need)
        df_nodes = pd.DataFrame(G.nodes(data=True))
        df_nodes['source_file'] = os.path.basename(f)
        dfs.append(df_nodes)

if dfs:
    merged_df = pd.concat(dfs, ignore_index=True)
    merged_df.to_csv(r"C:\Users\vnakka\Downloads\projInt\Complete\all_annotations.csv", index=False)
    print("✅ Merged CSV created at all_annotations.csv")
    print("Total rows:", len(merged_df))
else:
    print("⚠️ No GraphML files found!")
