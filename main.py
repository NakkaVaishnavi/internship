# main.py - Windows-friendly and warnings-minimized

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patches
import PIL
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from pytorch_lightning import LightningModule, LightningDataModule, Trainer
from effdet.config.model_config import efficientdet_model_param_dict
from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain
from effdet.efficientdet import HeadNet

# -------------------------------
# Helper functions for visualization
# -------------------------------
def get_rectangle_edges_from_pascal_bbox(bbox):
    xmin, ymin, xmax, ymax = bbox
    bottom_left = (xmin, ymax)
    width = xmax - xmin
    height = ymin - ymax
    return bottom_left, width, height

def draw_pascal_voc_bboxes(plot_ax, bboxes):
    for bbox in bboxes:
        bottom_left, width, height = get_rectangle_edges_from_pascal_bbox(bbox)
        rect_1 = patches.Rectangle(bottom_left, width, height, linewidth=4, edgecolor="black", fill=False)
        rect_2 = patches.Rectangle(bottom_left, width, height, linewidth=2, edgecolor="white", fill=False)
        plot_ax.add_patch(rect_1)
        plot_ax.add_patch(rect_2)

def show_image(image, bboxes=None, figsize=(10, 10)):
    fig, ax = plt.subplots(1, figsize=figsize)
    ax.imshow(image)
    if bboxes is not None:
        draw_pascal_voc_bboxes(ax, bboxes)
    plt.show()

# -------------------------------
# Dataset adaptor
# -------------------------------
class CarsDatasetAdaptor:
    def __init__(self, images_dir_path, annotations_dataframe):
        self.images_dir_path = Path(images_dir_path)
        self.annotations_df = annotations_dataframe
        self.images = self.annotations_df.image.unique().tolist()

    def __len__(self):
        return len(self.images)

    def get_image_and_labels_by_idx(self, index):
        image_name = self.images[index]
        image = PIL.Image.open(self.images_dir_path / image_name).convert("RGB")
        pascal_bboxes = self.annotations_df[self.annotations_df.image == image_name][
            ["xmin", "ymin", "xmax", "ymax"]
        ].values
        class_labels = np.ones(len(pascal_bboxes))
        return image, pascal_bboxes, class_labels, index

    def show_image(self, index):
        image, bboxes, class_labels, image_id = self.get_image_and_labels_by_idx(index)
        print(f"image_id: {image_id}")
        show_image(image, bboxes.tolist())
        print(class_labels)

# -------------------------------
# EfficientDet model creation
# -------------------------------
def create_model(num_classes=1, image_size=512, architecture="tf_efficientnetv2_l"):
    efficientdet_model_param_dict['tf_efficientnetv2_l'] = dict(
        name='tf_efficientnetv2_l',
        backbone_name='tf_efficientnetv2_l',
        backbone_args=dict(drop_path_rate=0.2),
        num_classes=num_classes,
        url='',
    )
    
    config = get_efficientdet_config(architecture)
    config.update({'num_classes': num_classes, 'image_size': (image_size, image_size)})
    net = EfficientDet(config, pretrained_backbone=True)
    net.class_net = HeadNet(config, num_outputs=config.num_classes)
    return DetBenchTrain(net, config)

# -------------------------------
# Albumentations transforms
# -------------------------------
def get_train_transforms(target_img_size=512):
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Resize(height=target_img_size, width=target_img_size),
            A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"])
    )

def get_valid_transforms(target_img_size=512):
    return A.Compose(
        [
            A.Resize(height=target_img_size, width=target_img_size),
            A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"])
    )

# -------------------------------
# EfficientDet Dataset class
# -------------------------------
class EfficientDetDataset(Dataset):
    def __init__(self, dataset_adaptor, transforms=get_valid_transforms()):
        self.ds = dataset_adaptor
        self.transforms = transforms

    def __getitem__(self, index):
        image, bboxes, labels, image_id = self.ds.get_image_and_labels_by_idx(index)
        sample = {"image": np.array(image, dtype=np.float32), "bboxes": bboxes, "labels": labels}
        sample = self.transforms(**sample)
        bboxes = np.array(sample["bboxes"])
        labels = sample["labels"]
        image = sample["image"]
        _, h, w = image.shape
        # Convert to yxyx format for EfficientDet
        bboxes[:, [0, 1, 2, 3]] = bboxes[:, [1, 0, 3, 2]]
        target = {
            "bboxes": torch.as_tensor(bboxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels),
            "image_id": torch.tensor([image_id]),
            "img_size": (h, w),
            "img_scale": torch.tensor([1.0])
        }
        return image, target, image_id

    def __len__(self):
        return len(self.ds)

# -------------------------------
# DataModule
# -------------------------------
class EfficientDetDataModule(LightningDataModule):
    def __init__(self, train_dataset_adaptor, validation_dataset_adaptor, 
                 train_transforms=get_train_transforms(), valid_transforms=get_valid_transforms(),
                 num_workers=0, batch_size=2):
        super().__init__()
        self.train_ds = train_dataset_adaptor
        self.valid_ds = validation_dataset_adaptor
        self.train_tfms = train_transforms
        self.valid_tfms = valid_transforms
        self.num_workers = num_workers
        self.batch_size = batch_size

    def train_dataset(self):
        return EfficientDetDataset(self.train_ds, self.train_tfms)

    def val_dataset(self):
        return EfficientDetDataset(self.valid_ds, self.valid_tfms)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset(), batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, collate_fn=self.collate_fn, drop_last=True, pin_memory=False
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset(), batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=self.collate_fn, drop_last=True, pin_memory=False
        )

    @staticmethod
    def collate_fn(batch):
        images, targets, image_ids = tuple(zip(*batch))
        images = torch.stack(images).float()
        boxes = [t["bboxes"].float() for t in targets]
        labels = [t["labels"].float() for t in targets]
        img_size = torch.tensor([t["img_size"] for t in targets]).float()
        img_scale = torch.tensor([t["img_scale"] for t in targets]).float()
        annotations = {"bbox": boxes, "cls": labels, "img_size": img_size, "img_scale": img_scale}
        return images, annotations, targets, image_ids

# -------------------------------
# LightningModule for EfficientDet
# -------------------------------
class EfficientDetModel(LightningModule):
    def __init__(self, num_classes=1, img_size=512, lr=0.0002):
        super().__init__()
        self.img_size = img_size
        self.model = create_model(num_classes=num_classes, image_size=img_size)
        self.lr = lr

    def forward(self, images, targets):
        return self.model(images, targets)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.lr)

    def training_step(self, batch, batch_idx):
        images, annotations, _, _ = batch
        losses = self.model(images, annotations)
        self.log("train_loss", losses["loss"], on_step=True, on_epoch=True, prog_bar=True, batch_size=len(images))
        return losses["loss"]

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        images, annotations, _, _ = batch
        outputs = self.model(images, annotations)
        self.log("valid_loss", outputs["loss"], on_step=True, on_epoch=True, prog_bar=True, batch_size=len(images))
        return {"loss": outputs["loss"]}

# -------------------------------
# Windows entry point
# -------------------------------
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")  # optional: hide minor warnings

    dataset_path = Path(r'C:/Users/vnakka/Downloads/archive (5)/data')
    train_data_path = dataset_path / 'training_images'
    annotations_csv = dataset_path / 'train_solution_bounding_boxes (1).csv'

    df = pd.read_csv(annotations_csv)
    cars_train_ds = CarsDatasetAdaptor(train_data_path, df)

    # Preview images
    cars_train_ds.show_image(0)
    cars_train_ds.show_image(3)

    dm = EfficientDetDataModule(
        train_dataset_adaptor=cars_train_ds, 
        validation_dataset_adaptor=cars_train_ds,
        num_workers=0,  # safe for Windows
        batch_size=2
    )
    model = EfficientDetModel(num_classes=1, img_size=512)

    trainer = Trainer(accelerator='cpu', devices=1, max_epochs=5, num_sanity_val_steps=1)
    trainer.fit(model, dm)

    # Save model
    torch.save(model.state_dict(), 'trained_effdet.pth')
