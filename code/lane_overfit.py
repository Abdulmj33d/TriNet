import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_loader import BDD, collate_fn
from trunk import Trunk
from lane_head import LaneHead

class LaneNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Trunk()
        self.lane_head = LaneHead()

    def forward(self, x):
        feats = self.trunk(x)
        return self.lane_head(feats['p2'])


# overfitting a sample to check if wiring is correct all around
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'training is running on {device}')

    data = BDD(root= r'data', split= 'train')
    loader = DataLoader(data, batch_size= 4, shuffle= False, collate_fn = collate_fn)
    imgs, lanes, _, _ = next(iter(loader))
    imgs = imgs.to(device)
    lanes = lanes.float().unsqueeze(1).to(device)

    model = LaneNet().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)

    model.train()
    for step in range(201):
        optimizer.zero_grad()
        loss = loss_fn(model(imgs), lanes)
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(step, round(loss.item(), 4))




    
