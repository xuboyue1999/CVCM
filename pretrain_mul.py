import torch.optim

import util.loader as loader
import argparse
import os
import sys
import numpy as np
from engine.launch import launch
from model.model import RADDet
from model.model_view2 import RADDet as RADDet_view2
from utils.collect_env import collect_env_info
from utils.dist_utils import get_rank
from dataset.radar_dataset_multiple import RararDataset
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from model.yolo_head import decodeYolo, yoloheadToPredictions, nms
from model.yolo_loss import RadDetLoss
from utils.optimizer_utils import LinearWarmupCosineAnnealingLR
from metrics import mAP
import utils.dist_utils as dist_utils
# from model.cam_model import YOLO_MODEL
from model.vision_model import SwinTransformer
from lightly.loss.ntx_ent_loss import NTXentLoss
from model.CMD_mix import CMD
from model.yolo_vision_model import YOLOv9Encoder

def main(args):
    # initialization
    # np.set_printoptions(formatter={'float': '{: 0.3f}'.format}, suppress=True)
    env_str = collect_env_info()
    device = "cuda:2" if torch.cuda.is_available() else "cpu"

    print(env_str)

    config = loader.readConfig(config_file_name="./config_files/config_pretrain_multiple.json")
    config_data = config["DATA"]
    config_radar = config["RADAR_CONFIGURATION"]
    config_model = config["MODEL"]
    config_train = config["TRAIN"]
    config_evaluate = config["EVALUATE"]
    config_view2 = loader.readConfig(config_file_name="./config_files/config_view2.json")

    # load anchor boxes with order
    anchor_boxes = loader.readAnchorBoxes(anchor_boxes_file="./anchors.txt")
    num_classes = len(config_data["all_classes"])

    ### NOTE: using the yolo head shape out from rad_model for data generator ###
    ra_model = RADDet(config_model, config_data, config_train, anchor_boxes, pretrain=True)
    ra_model.to(device)
    print('ra_model = ',sum(p.numel() for p in ra_model.parameters() if p.requires_grad))
    rd_model = RADDet_view2(config_view2["MODEL"], config_data, config_train, anchor_boxes, pretrain=True)
    rd_model.to(device)
    print('rd_model = ',sum(p.numel() for p in rd_model.parameters() if p.requires_grad))
    ad_model = RADDet_view2(config_view2["MODEL"], config_data, config_train, anchor_boxes, pretrain=True)
    ad_model.to(device)
    # rd_model = None
    # ad_model = None
    # img_model = None
    img_model = YOLOv9Encoder("checkpoint/yolov9-c.yaml", "checkpoint/yolov9-c-statedict.pt")
    img_model.to(device)

    # cam_model = YOLO_MODEL(pretrain=True)
    # cam_model.to(device)
    # img_model = SwinTransformer(embed_dim=96,
    #         depths=[2, 2, 6, 2],
    #         num_heads=[3, 6, 12, 24],
    #         window_size=7,
    #         ape=False,
    #         drop_path_rate=0.1,
    #         patch_norm=True)


    # img_model.to(device)
    # state_dict = torch.load("mask_rcnn_swin_tiny_patch4_window7_1x.pth")["state_dict"]
    # state_dict_ = {}
    # for k, v in state_dict.items():
    #     if k.startswith("backbone"):
    #         state_dict_[k[9:]] = v
    # img_model.load_state_dict(state_dict_)

    model = CMD(ra_model, rd_model, ad_model, img_model)
    model.to(device)

    train_dataset = RararDataset(config_data, config_train, config_model,
                                 config_model["feature_out_shape"], anchor_boxes, dType="train", dataset=["raddet"])
    validate_dataset = RararDataset(config_data, config_train, config_model,
                                    config_model["feature_out_shape"], anchor_boxes, dType="validate", dataset=["raddet"])

    train_loader = DataLoader(train_dataset,
                              batch_size=config_train["batch_size"]//args.num_gpus,
                              shuffle=True,
                              num_workers=4,
                              pin_memory=True,
                              drop_last=True,
                              persistent_workers=True)

    validate_loader = DataLoader(validate_dataset,
                                 batch_size=config_train["batch_size"]//args.num_gpus,
                                 shuffle=True,
                                 num_workers=4,
                                 pin_memory=True,
                                 drop_last=True,
                                 persistent_workers=True)

    # test_dataset = RararDataset(config_data, config_train, config_model,
    #                             config_model["feature_out_shape"], anchor_boxes, dType="test")    # 2032
    # test_loader = DataLoader(test_dataset,
    #                          batch_size=config_train["batch_size"]//args.num_gpus,
    #                          shuffle=False,
    #                          num_workers=4,
    #                          pin_memory=True,
    #                          persistent_workers=True)
    if get_rank() == 0:
        ### NOTE: training settings ###
        logdir = os.path.join(config_train["log_dir"], "pretrain", config["NAME"] + "-" + config_data["RAD_dir"] +
                              "-b_" + str(config_train["batch_size"]) + "lr_" + str(config_train["learningrate_init"]))
        # logdir = os.path.join(config_evaluate["log_dir"], config["NAME"] + "-" + config_data["RAD_dir"] +
        #                       "-b_" + str(config_train["batch_size"]) +
        #                       "-lr_" + str(config_train["learningrate_init"]))
        if not os.path.exists(logdir):
            os.makedirs(logdir)
        writer = SummaryWriter(logdir=logdir)
        log_specific_dir = os.path.join(logdir, "ckpt")
        if not os.path.exists(log_specific_dir):
            os.makedirs(log_specific_dir)
    
    optimizer = torch.optim.Adam(params=model.get_learnable_parameters(), lr=config_train["learningrate_init"], betas=(0.9, 0.99))

    scheduler = LinearWarmupCosineAnnealingLR(optimizer,
                                              warmup_epochs=config_train["warmup_steps"],
                                              eta_min=config_train["learningrate_end"],
                                              max_epochs=config_train["epochs"],
                                              warmup_start_lr=config_train["learningrate_init"])

    anchor_boxes = torch.tensor(anchor_boxes, dtype=torch.float32).to(device)
    input_size = torch.tensor(list(config_model["input_shape"]), dtype=torch.float32).to(device)

    criterion = NTXentLoss(temperature = 0.1).to(device)
    step, best_loss = 0, 1e5
    for i in range(config_train["epochs"]):
        for d in train_loader:
            data, img = d
            data = data.to(device) # torch.Size([4, 64, 256, 256])
            img = img.to(device)
            # print(data.shape, label.shape, raw_boxes.shape, data.device)
            
            # total_loss, loss_dict = model(data, img)

            model_total_loss, loss_dict = model(data, img)

            # ---- recompute weighted loss: lambda*L_CV + (1-lambda)*L_CM ----
            loss_cv = 0.0
            if "ra_rd_loss" in loss_dict:
                loss_cv = loss_cv + loss_dict["ra_rd_loss"]
            if "ra_ad_loss" in loss_dict:
                loss_cv = loss_cv + loss_dict["ra_ad_loss"]
            if "rd_ad_loss" in loss_dict:
                loss_cv = loss_cv + loss_dict["rd_ad_loss"]

            loss_cm = loss_dict.get("ra_img_loss", None)
            if loss_cm is None:
                # 如果你们某些实验不启用 cross-modal，就置 0
                loss_cm = 0.0 * loss_cv

            lam = 0.75
            total_loss = lam * loss_cv +  loss_cm

            # 保留原始 total_loss，方便你排查
            loss_dict["total_loss_raw"] = model_total_loss
            loss_dict["loss_cv"] = loss_cv
            loss_dict["loss_cm"] = loss_cm
            loss_dict["total_loss"] = total_loss  # 覆盖/统一口径（验证时会用 total_loss 键）
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            total_loss_r = total_loss.cpu().detach()
            if get_rank() == 0:
                writer.add_scalar("lr", optimizer.param_groups[0]['lr'], global_step=step)
                for k, v in loss_dict.items():
                    writer.add_scalar("loss/"+k, v.cpu().detach(), global_step=step)
                writer.flush()
            step += 1

            if get_rank() == 0:
                print("\r=======> epochs: %4d, train step: %4d, lr: %.10f, total_loss: %6.2f, " %
                      (i, step, optimizer.param_groups[0]['lr'], total_loss_r), end=" ")
        if get_rank() == 0:
            print(f"\nepochs: {i}, start validation")
            mean_ap_test = 0.0
            
            all_loss_test = {"total_loss": []}
            if ad_model:
                all_loss_test["ra_ad_loss"] = []
            if rd_model:
                all_loss_test["ra_rd_loss"] = []
            if img_model:
                all_loss_test["ra_img_loss"] = []

            all_loss_test["rd_ad_loss"] = []

            # for class_id in range(num_classes):
            #     ap_all_class.append([])
            model.eval()
            for d in validate_loader:
                with torch.no_grad():
                    data, img = d
                    data = data.to(device)
                    # img = img.to(device)

                    _, loss_dict = model(data, None)
                    for k, v in loss_dict.items():
                        all_loss_test[k].append(v.cpu().detach())

            total_loss = np.mean(all_loss_test["total_loss"])
            print("-------> val loss: %.6f" % total_loss)

            ### NOTE: validate loss ###
            for k, v in all_loss_test.items():
                writer.add_scalar("validate_loss/"+k, np.mean(v), global_step=i)
            writer.flush()

            if i < 100:
                suffix = "epoch100"
            elif i < 150:
                suffix = "epoch150"
            else:
                suffix = "epoch200"

            ckpt_file_path = os.path.join(log_specific_dir, suffix+"last.pth")
            with open(ckpt_file_path, 'wb') as f:
                torch.save(ra_model.state_dict(), f)
                print("Saving checkpoint to {}".format(ckpt_file_path))
            if total_loss < best_loss:
                best_loss = total_loss
                ckpt_file_best_path = os.path.join(log_specific_dir, suffix+"ra_best.pth")
                with open(ckpt_file_best_path, 'wb') as f:
                    torch.save(ra_model.state_dict(), f)

                if rd_model:
                    ckpt_file_best_path = os.path.join(log_specific_dir, suffix+"rd_best.pth")
                    with open(ckpt_file_best_path, 'wb') as f:
                        torch.save(rd_model.state_dict(), f)

                if ad_model:
                    ckpt_file_best_path = os.path.join(log_specific_dir, suffix+"ad_best.pth")
                    with open(ckpt_file_best_path, 'wb') as f:
                        torch.save(ad_model.state_dict(), f)

                print("Current rad_model is the best rad_model at present, and it is saved to {}".format(ckpt_file_best_path))
        if dist_utils.get_world_size() > 1 and dist_utils.get_world_size() > 0:
            torch.distributed.barrier()
        model.train()
        scheduler.step()


def get_parse():
    parser = argparse.ArgumentParser(description='Args for segmentation rad_model.')
    parser.add_argument("--num-gpus", type=int,
                        default=1,
                        help="The number of gpus.")
    parser.add_argument("--num-machines", type=int,
                        default=1,
                        help="The number of machines.")
    parser.add_argument("--machine-rank", type=int,
                        default=0,
                        help="The rank of current machine.")
    port = 2 ** 15 + 2 ** 14 + hash(os.getuid() if sys.platform != "win32" else 1) % 2 ** 14
    parser.add_argument("--dist_url", type=str,
                        default="tcp://127.0.0.1:{}".format(port),
                        help="initialization URL for pytorch distributed backend.")
    parser.add_argument("--eval-only", action="store_true", help="perform evaluation only")
    parser.add_argument("--resume", action="store_true", help="resume from previous ckpt file")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_parse()
    print("Command Line Args: ", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=None,
        args=(args,),
    )