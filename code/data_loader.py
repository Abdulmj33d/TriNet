import cv2, json, random
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt




det_classes = ['car', 'truck', 'bus', 'person', 'traffic sign']
det_id = {c:i for i,c in enumerate(det_classes)}


transform_pipeline = A.Compose([
    A.Resize(360, 640),
    A.PadIfNeeded(384, 640, position= 'top_left', border_mode= cv2.BORDER_CONSTANT),
    A.Normalize(),
    A.ToTensorV2(),
], bbox_params= A.BboxParams(coord_format= 'pascal_voc', label_fields= ['labels']))


class BDD(Dataset):
        def __init__(self, root, split, transform= transform_pipeline):
            # self.img_dir = Path(img_dir)
            # try:
            #     self.mask_dir = Path(mask_dir)
            # except TypeError:
            #     print("No masks path, will ignore for this class")
            #     pass
                 
            # self.json_files = sorted(Path(det_dir).glob('*.json'))
            root = Path(root)
            self.img_dir = root / '100k' / split
            self.mask_dir = root / 'labels' / split
            self.json_files = sorted((root / "boxes" / "100k" / split).glob('*.json'))
            self.transform = transform

        def __len__(self):
            return len(self.json_files)

        def __getitem__(self, idx):
            jf = self.json_files[idx]
            name = jf.stem

            img = cv2.imread(str(self.img_dir/f'{name}.jpg'))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(str(self.mask_dir/f'{name}_drivable_id.png'), cv2.IMREAD_GRAYSCALE)
            lane = (mask == 0).astype(np.uint8)

            boxes, labels = [] , []
            for obj in json.load(open(jf))['frames'][0]['objects']:
                if obj['category'] in det_id and 'box2d' in obj:
                    b = obj['box2d']
                    x1, y1 = max(b["x1"], 0), max(b["y1"], 0)
                    x2, y2 = min(b["x2"], 1280), min(b["y2"], 720)

                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(det_id[obj["category"]])

            boxes = np.asarray(boxes, dtype= np.float32).reshape(-1, 4) # new albumentation .bbox requirements
            out = self.transform(image= img, mask= lane, bboxes= boxes, labels= labels)
            return out["image"], out["mask"], out["bboxes"], out["labels"]

# group images as one batch and make it more readable for our model 
def collate_fn(batch):
    imgs, lanes, boxes, labels = zip(*batch)

    imgs = torch.stack(imgs)
    lanes = torch.stack([l.long() for l in lanes])
    boxes = [torch.tensor(b, dtype= torch.float32).reshape(-1,4) for b in boxes]
    labels = [torch.tensor(l, dtype= torch.long) for l in labels]
    

    return imgs, lanes, boxes, labels


# def fake_sample(n_boxes):
#     img = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)
#     lane = np.random.rand(720, 1280) > 0.5
#     boxes = [[10, 20, 110, 220]] * n_boxes
#     labels = [0] * n_boxes
#     return img, lane, boxes, labels

# """Test out collate_fn and try to understand what is happening"""
# batch = [fake_sample(n) for n in (3, 0, 7)]

# print("BEFORE")
# for img, lane, b, l in batch:
#     print(type(img).__name__, img.shape, img.dtype, "|", lane.shape, lane.dtype,
#           "|", len(b), "boxes |", len(l), "labels")

# imgs, lanes, boxes, labels = collate_fn(batch)

# print("\nAFTER")

# print(imgs.shape, imgs.dtype)                 # (3, 3, 720, 1280) float32
# print(lanes.shape, lanes.dtype)               # (3, 720, 1280) int64
# print([b.shape for b in boxes])               # [(3, 4), (0, 4), (7, 4)]
# print([l.shape for l in labels])              # [(3,), (0,), (7,)]



VIZ = A.Compose([
    A.Resize(360, 640),
    A.PadIfNeeded(384, 640, position="top_left", border_mode=cv2.BORDER_CONSTANT),
], bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]))

viz_data = BDD(r"data", "train", transform=VIZ)

fig, axes = plt.subplots(3, 3, figsize=(15, 9))

for ax in axes.flat:
    img, lane, boxes, labels = viz_data[random.randrange(len(viz_data))]

    lane = lane.astype(bool)
    img[lane] = (0.5 * img[lane] + [25, 0, 0]).astype(np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    ax.imshow(img)
    ax.axis("off")

plt.tight_layout()
plt.show()