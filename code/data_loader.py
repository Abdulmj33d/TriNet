import cv2, json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset, DataLoader


det_classes = ['car', 'truck', 'bus', 'person', 'traffic sign']
det_id = {c:i for i,c in enumerate(det_classes)}

img_train_dir = r'data\100k\train'
mask_train_dir = r'data\labels\train'
boxes_train_dir = r'data\boxes\100k\train'


class bdd(Dataset):
        def __init__(self, img_dir, mask_dir, det_dir):
            self.img_dir = Path(img_dir)
            self.mask_dir = Path(mask_dir)
            self.json_files = sorted(Path(det_dir).glob('*.json'))

        def __len__(self):
            return len(self.json_files)

        def __getitem__(self, idx):
            jf = self.json_files[idx]
            name = jf.stem

            img = cv2.imread(str(self.img_dir/f'{name}.jpg'))
            mask = cv2.imread(str(self.mask_dir/f'{name}_drivable_id.png'), cv2.IMREAD_GRAYSCALE)
            lane = (mask == 0)

            boxes, labels = [] , []
            for obj in json.load(open(jf))['frames'][0]['objects']:
                if obj['category'] in det_id and 'box2d' in obj:
                    b = obj['box2d']
                    boxes.append([b['x1'], b['y1'], b['x2'], b['y2']])
                    labels.append(det_id[obj['category']])

            return img, lane, boxes, labels


train_data = bdd(img_dir= img_train_dir, mask_dir= mask_train_dir, det_dir= boxes_train_dir)


img, lane, boxes, labels = train_data[0]
img[lane] = (0.5 * img[lane]+ [0, 0, 127]).astype(np.uint8)
cv2.imshow("ego lane", img); cv2.waitKey(0)
