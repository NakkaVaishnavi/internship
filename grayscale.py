import os
import cv2
import shutil

# Input dataset directories
DATASET_DIRS = [
    r"C:\Users\vnakka\Downloads\TemplMatch\Complete\Dataset PID",
    r"C:\Users\vnakka\Downloads\TemplMatch\Complete\PID2Graph OPEN100",
    r"C:\Users\vnakka\Downloads\TemplMatch\Complete\PID2Graph Synthetic"
]

# Output root directory (all processed datasets will go here)
OUTPUT_ROOT = r"C:\Users\vnakka\Downloads\TemplMatch\GrayscaleDatasets"

# Create output root if not exists
os.makedirs(OUTPUT_ROOT, exist_ok=True)

def process_dataset(input_dir):
    # Make a subfolder inside OUTPUT_ROOT with the same dataset name
    dataset_name = os.path.basename(input_dir)
    output_dir = os.path.join(OUTPUT_ROOT, dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    for file in os.listdir(input_dir):
        input_path = os.path.join(input_dir, file)

        # Handle images
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            # Convert to grayscale
            img = cv2.imread(input_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Save grayscale image in new folder
            output_image_path = os.path.join(output_dir, file)
            cv2.imwrite(output_image_path, gray)

            # Copy corresponding graphml file if exists
            graphml_path = os.path.splitext(input_path)[0] + ".graphml"
            if os.path.exists(graphml_path):
                shutil.copy(graphml_path, output_dir)

        # Optionally copy standalone graphml files too (if any)
        elif file.lower().endswith(".graphml"):
            shutil.copy(input_path, output_dir)

    print(f"Processed {input_dir} → {output_dir}")

if __name__ == "__main__":
    for dataset in DATASET_DIRS:
        process_dataset(dataset)

    print(f"\nAll datasets converted to grayscale and stored at: {OUTPUT_ROOT}")
