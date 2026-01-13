from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
from main import CarsDatasetAdaptor, EfficientDetModel
import pandas as pd
from torchvision.ops import nms
import matplotlib.patches as patches

# -------------------------------
# Load trained model
# -------------------------------
model = EfficientDetModel(num_classes=1, img_size=512)
model.load_state_dict(torch.load('trained_effdet.pth', map_location='cpu'))
model.eval()

# -------------------------------
# Load dataset
# -------------------------------
dataset_path = Path(r'C:/Users/vnakka/Downloads/archive (5)/data')
train_data_path = dataset_path / 'training_images'
annotations_csv = dataset_path / 'train_solution_bounding_boxes (1).csv'
df = pd.read_csv(annotations_csv)
cars_train_ds = CarsDatasetAdaptor(train_data_path, df)

# -------------------------------
# Draw bounding boxes manually
# -------------------------------
def draw_boxes(ax, boxes, color, label):
    for box in boxes:
        x1, y1, x2, y2 = box
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=3,
            edgecolor=color,
            facecolor='none'
        )
        ax.add_patch(rect)
    ax.set_title(label)

# -------------------------------
# Prediction function with NMS
# -------------------------------
def predict(model, image, conf_thresh=0.2, iou_thresh=0.5):
    model.eval()
    orig_w, orig_h = image.size
    resized_img = image.resize((512, 512))
    tensor = torch.tensor(np.array(resized_img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    dummy_targets = {
        "bbox": [torch.tensor([[0.0, 0.0, 0.0, 0.0]])],
        "cls": [torch.tensor([1.0])],
        "img_size": torch.tensor([(512, 512)]).float(),
        "img_scale": torch.tensor([1.0]).float(),
    }

    with torch.no_grad():
        outputs = model.model(tensor, dummy_targets)
        detections = outputs["detections"].detach().cpu().numpy()[0]

    detections = detections[detections[:, 4] > conf_thresh]

    if len(detections) == 0:
        print("⚠️ No detections found.")
        return np.zeros((0, 4))

    boxes = torch.tensor(detections[:, :4])
    scores = torch.tensor(detections[:, 4])
    keep = nms(boxes, scores, iou_thresh)
    boxes = boxes[keep].numpy()

    # Rescale boxes to original size
    scale_x, scale_y = orig_w / 512, orig_h / 512
    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    print(f"✅ {len(boxes)} box(es) kept after NMS.")
    return boxes

# -------------------------------
# Compare predictions vs ground truth
# -------------------------------
def compare_bboxes_for_image(image, predicted_bboxes, actual_bboxes, figsize=(18, 8)):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.imshow(image)
    draw_boxes(ax1, predicted_bboxes, 'red', 'Predicted')

    ax2.imshow(image)
    draw_boxes(ax2, actual_bboxes, 'lime', 'Ground Truth')

    plt.show()

# -------------------------------
# Run inference
# -------------------------------
image1, truth_bboxes1, _, _ = cars_train_ds.get_image_and_labels_by_idx(0)
truth_bboxes1 = np.array(truth_bboxes1)

predicted_bboxes1 = predict(model, image1, conf_thresh=0.2, iou_thresh=0.5)
compare_bboxes_for_image(image1, predicted_bboxes1, truth_bboxes1)

print("🎯 Inference complete.")
