from ultralytics import YOLO
import torch
import torch.nn as nn

class YOLO_MODEL(nn.Module):
    def __init__(self, feat_dim=512*15*20, pretrain=False):
        super(YOLO_MODEL, self).__init__()
        yolo = YOLO("yolov8s.pt")
        self.model = yolo.model.model
        self.pretrain = pretrain
        # if pretrain:
        #     self.inv_head = nn.Sequential(
        #                 nn.Linear(feat_dim, 512),
        #                 nn.BatchNorm1d(512),
        #                 nn.ReLU(inplace=True),
        #                 nn.Linear(512, 256)
        #                 )

    def forward(self, image):
        features = []
        # indexes = [0, 1, 3, 5, 7]
        # indexes = [3, 5, 7]
        # out = image
        # for i in range(9):
        #     out = self.model[i](out)
        #     if i in indexes:
        #         features.append(out)
        with torch.no_grad():
            out = image
            for i in range(8):
                out = self.model[i](out)
        return out
        # torch.Size([4, 512, 15, 20])
        # torch.Size([4, 153600])
        # if self.pretrain:
        #     # print(out.shape)
        #     out = torch.flatten(out, 1)
        #     # print(out.shape)
        #     out = self.inv_head(out)
        #     # exit(0)
        #     return out