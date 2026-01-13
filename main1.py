import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
import PIL.Image
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from pytorch_lightning import LightningDataModule
from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain

# -------------------------------
# Albumentations Transforms
# -------------------------------
def get_train_transforms(target_img_size=512):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Resize(height=target_img_size, width=target_img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]))

# -------------------------------
# Dataset Adaptor
# -------------------------------
class CarsDatasetAdaptor:
    def __init__(self, annotations_dataframe):
        self.annotations_df = annotations_dataframe
        self.images = self.annotations_df.image.unique().tolist()
        self.label_to_id = {
            "arrow": 1, "crossing": 2, "general": 3, "inlet/outlet": 4,
            "instrumentation": 5, "pump": 6, "tank": 7, "valve": 8
        }

    def __len__(self):
        return len(self.images)

    def get_image_and_labels_by_idx(self, index):
        image_name = self.images[index]
        image_path = self.annotations_df[self.annotations_df.image == image_name]["full_path"].values[0]
        image = PIL.Image.open(image_path).convert("RGB")
        bboxes = self.annotations_df[self.annotations_df.image == image_name][["xmin", "ymin", "xmax", "ymax"]].values.astype(np.float32)
        labels_str = self.annotations_df[self.annotations_df.image == image_name]["label"].values
        class_labels = np.array([self.label_to_id[lbl] for lbl in labels_str])
        return image, bboxes, class_labels, index

# -------------------------------
# EfficientDet Dataset
# -------------------------------
class EfficientDetDataset(Dataset):
    def __init__(self, dataset_adaptor, transforms=get_train_transforms()):
        self.ds = dataset_adaptor
        self.transforms = transforms

    def __getitem__(self, index):
        image, bboxes, labels, image_id = self.ds.get_image_and_labels_by_idx(index)
        image_np = np.array(image).astype(np.float32)
        h, w = image_np.shape[:2]

        bboxes[:, 0] = np.clip(bboxes[:, 0], 0, w)
        bboxes[:, 2] = np.clip(bboxes[:, 2], 0, w)
        bboxes[:, 1] = np.clip(bboxes[:, 1], 0, h)
        bboxes[:, 3] = np.clip(bboxes[:, 3], 0, h)
        valid_mask = (bboxes[:, 2] > bboxes[:, 0]) & (bboxes[:, 3] > bboxes[:, 1])
        bboxes = bboxes[valid_mask]
        labels = labels[valid_mask]

        if len(bboxes) == 0:
            return self.__getitem__((index + 1) % len(self.ds))

        sample = {"image": image_np, "bboxes": bboxes, "labels": labels}
        sample = self.transforms(**sample)

        bboxes = np.array(sample["bboxes"])
        labels = np.array(sample["labels"])
        image_tensor = sample["image"]

        bboxes[:, [0, 1, 2, 3]] = bboxes[:, [1, 0, 3, 2]]  # Convert to yxyx

        target = {
            "bbox": torch.as_tensor(bboxes, dtype=torch.float32),
            "cls": torch.as_tensor(labels, dtype=torch.long),
            "image_id": torch.tensor([image_id]),
            "img_size": (h, w),
            "img_scale": torch.tensor([1.0])
        }

        return image_tensor, target, image_id

    def __len__(self):
        return len(self.ds)

# -------------------------------
# Lightning DataModule
# -------------------------------
class PIDDatasetDataModule(LightningDataModule):
    def __init__(self, dataset, batch_size=2, num_workers=0, val_split=0.1):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split

    def setup(self, stage=None):
        val_size = int(len(self.dataset) * self.val_split)
        train_size = len(self.dataset) - val_size
        self.train_dataset, self.val_dataset = random_split(self.dataset, [train_size, val_size])

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=self.collate_fn)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=self.collate_fn)

    @staticmethod
    def collate_fn(batch):
        images, targets, image_ids = zip(*batch)
        images = torch.stack(images)
        return images, list(targets), list(image_ids)

# -------------------------------
# Main Execution
# -------------------------------
if __name__ == "__main__":
    train_csv = "C:/Users/vnakka/Downloads/projInt/Complete/converted_csv/train_resolved.csv"
    train_df = pd.read_csv(train_csv)
    train_ds = CarsDatasetAdaptor(train_df)
    train_effdet_ds = EfficientDetDataset(train_ds)

    pid_data_module = PIDDatasetDataModule(dataset=train_effdet_ds, batch_size=2, num_workers=0, val_split=0.1)
    pid_data_module.setup()

    images, targets, image_ids = next(iter(pid_data_module.train_dataloader()))

    model_name = "tf_efficientdet_d0"
    config = get_efficientdet_config(model_name)
    config.num_classes = 8
    model = EfficientDet(config, pretrained_backbone=True)
    model = DetBenchTrain(model, config)
    model.train()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    images = images.to(device)

    # 🔁 Forward pass one image at a time to avoid list indexing error
    total_loss = 0.0
    for img, tgt in zip(images, targets):
        loss_dict = model(img.unsqueeze(0), [tgt])  # wrap target in list
        loss = sum(loss for loss in loss_dict.values())
        total_loss += loss
        print("Loss dict:", loss_dict)

    print("Total loss:", total_loss.item())