import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
import os
import random
import numpy as np

def train(args):
    seed_list = copy.deepcopy(args["seed"])
    device = copy.deepcopy(args["device"])

    for seed in seed_list:
        args["seed"] = seed
        args["device"] = device
        _train(args)


def _train(args):

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, args['increment'])
    
    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs"
    logging.basicConfig(level=logging.INFO,format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    _set_device(args)
    data_manager = DataManager(args["dataset"],args["shuffle"],1993,args["init_cls"],args["increment"])
    _set_random(args["seed"])
    model = factory.get_model(args["model_name"], args)
    model.save_dir=logs_name

    cnn_curve_fusion = {"top1": [], "top5": []}
    cnn_curve_wo_fusion = {"top1": [], "top5": []}

    for task in range(data_manager.nb_tasks):
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        logging.info('begin training task ', task)
        model.incremental_train(data_manager)

        logging.info('begin evaluation task ', task)
        cnn_accy_fusion,ann_accy_wo_fusion = model.eval_task()
        model.after_task()


        cnn_curve_fusion["top1"].append(cnn_accy_fusion["top1"])
        cnn_curve_wo_fusion["top1"].append(ann_accy_wo_fusion["top1"])
        cnn_curve_fusion["top5"].append(cnn_accy_fusion["top5"])
        cnn_curve_wo_fusion["top5"].append(ann_accy_wo_fusion["top5"])
        logging.info("CNN top1 curve fusion: {}".format(cnn_curve_fusion["top1"]))
        logging.info("CNN top1 curve w/o fusion: {}".format(cnn_curve_wo_fusion["top1"]))
        logging.info("CNN top5 curve fusion: {}".format(cnn_curve_fusion["top5"]))
        logging.info("CNN top5 curve w/o fusion: {}".format(cnn_curve_wo_fusion["top5"]))

        logging.info('Last Accuracy (CNN) fusion:', cnn_curve_fusion["top1"][-1])
        logging.info('Last Accuracy (CNN) w/o fusion:', cnn_curve_wo_fusion["top1"][-1])

        
        logging.info("Average Accuracy (CNN) fusion: {}".format(sum(cnn_curve_fusion["top1"])/len(cnn_curve_fusion["top1"])))
        logging.info("Average Accuracy (CNN) w/o fusion: {}".format(sum(cnn_curve_wo_fusion["top1"])/len(cnn_curve_wo_fusion["top1"])))
    
    logging.info('--------end-----------')
def _set_device(args):
    device_type = args["device"]
    gpus = []

    for device in device_type:
        if device_type == -1:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(device))

        gpus.append(device)

    args["device"] = [0]


def _set_random(seed):
    torch.manual_seed(seed-1992)
    torch.cuda.manual_seed(seed-1992)
    torch.cuda.manual_seed_all(seed-1992)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
