import torch.nn as nn
from model.backbone_radarResNet import build_backbone
from model.yolo_head import singleLayerHead
import torch

class RADDet(nn.Module):
    def __init__(self, config_model, config_data, config_train, anchor_boxes, pretrain=False):
        super(RADDet, self).__init__()
        assert (isinstance(config_model["input_shape"], tuple) or isinstance(config_model["input_shape"], list))
        self.input_size = list(config_model["input_shape"])
        self.input_channels = self.input_size[-1]
        self.num_class = len(config_data["all_classes"])
        self.anchor_boxes = anchor_boxes
        self.yolohead_xyz_scales = config_model["yolohead_xyz_scales"]
        self.focal_loss_iou_threshold = config_train["focal_loss_iou_threshold"]
        self.yolo_feature_size = config_model["yolo_feature_size"]
        self.backbone = build_backbone(config_model)
        self.yolo_head = singleLayerHead(num_anchors=len(self.anchor_boxes),
                                         num_class=self.num_class,
                                         last_channel=int(self.yolo_feature_size[-1]/4),
                                         in_feature_size=self.yolo_feature_size)

        self.pretrain = pretrain
        # if pretrain:
        #     self.inv_head = nn.Sequential(
        #         nn.Linear(256*16*16, 512),
        #         nn.BatchNorm1d(512),
        #         nn.ReLU(inplace=True),
        #         nn.Linear(512, 256)
        #         )


    def forward(self, input):
        feats = self.backbone(input)


        bk_out = feats[-1] # 256, 16, 16
        # print(bk_out.shape)
        if self.pretrain:
            # bk_out = torch.flatten(bk_out, 1)
            # bk_out = self.inv_head(bk_out)
            return bk_out

        out = self.yolo_head(bk_out)
        return bk_out, out