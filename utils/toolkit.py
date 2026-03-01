import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def kernel(x, X, gamma):
    """
    Args:
        x: input data
        X: static center embeddings
        gamma: Guassian kernel hyperparameter
    """
    with torch.no_grad():
        btch = 32
        ker = torch.exp(((X[:btch, :] - x.unsqueeze(1)) ** 2).sum(dim=-1).mul_(-1. * gamma))
        for i in range(1, math.ceil(X.size(0) / btch)):
            ker_new = torch.exp(
                ((X[i * btch:(i + 1) * btch, :] - x.unsqueeze(1)) ** 2).sum(dim=-1).mul_(-1. * gamma))
            ker = torch.cat((ker, ker_new), 1)
    return ker



def linear_kernel(x, X):
    return x @ X.T


def cos_kernel(x, X):
    return 1 - linear_kernel(x, X)


def sample_per_class(dataset, n, num_classes=1000):
    indices_per_class = [[] for _ in range(num_classes)]
    for idx, (_, label) in enumerate(dataset.imgs):
        indices_per_class[label].append(idx)

    sampled_indices = [idx for indices in indices_per_class for idx in np.random.choice(indices, n, replace=False)]
    return sampled_indices


def generate_mixture_weights(num_samples, mean1=1, std1=0.5,min=0.25, device='cpu',norm=True):
    # 混合比例，mix_ratio 定义了从第一个分布生成的样本比例
   
    # 从两个高斯分布中采样
    weights = torch.normal(mean=mean1, std=std1, size=(num_samples,)).to(device)

    
    # 将所有值小于0的权重设置为 1e-3
    mixture_weights = torch.clamp(weights, min=min,max=2-min)
    if norm :
        mixture_weights = mixture_weights * len(mixture_weights) / sum(mixture_weights)
    return mixture_weights

def count_parameters(model, trainable=False):
    if trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def tensor2numpy(x):
    return x.cpu().data.numpy() if x.is_cuda else x.data.numpy()


def target2onehot(targets, n_classes):
    onehot = torch.zeros(targets.shape[0], n_classes).to(targets.device)
    onehot.scatter_(dim=1, index=targets.long().view(-1, 1), value=1.0)
    return onehot


def makedirs(path):
    if not os.path.exists(path):
        os.makedirs(path)


def accuracy(y_pred, y_true, nb_old, increment=10,increment2=10):
    assert len(y_pred) == len(y_true), "Data length error."
    fine_grained_acc = {}
    cross_acc = {}
    all_acc = {}
    all_acc["total"] = np.around( (y_pred == y_true).sum() * 100 / len(y_true), decimals=2)

    # Grouped accuracy
    for class_id in range(0, np.max(y_true), increment):
        idxes = np.where(np.logical_and(y_true >= class_id, y_true < class_id + increment) )[0]
        label = "{}-{}".format( str(class_id).rjust(2, "0"), str(class_id + increment - 1).rjust(2, "0") )
        all_acc[label] = np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2)

    for class_id in range(0, np.max(y_true), increment2):
        idxes = np.where(np.logical_and(y_true >= class_id, y_true < class_id + increment2) )[0]
        for class_id2 in range(0, np.max(y_true), increment2):
            label = "{}-{}".format( str(class_id//increment2).rjust(1, "0"), str(class_id2//increment2).rjust(1, "0") )
            cross_acc[label] = str(np.around((np.logical_and(y_pred[idxes]>=class_id2, y_pred[idxes] < class_id2 + increment2) ).sum() * 100 / len(idxes), decimals=2)).rjust(5, " ")

    for class_id in range(0, np.max(y_true)+1):
        idxes = np.where(np.logical_and(y_true >= class_id, y_true < class_id + 1) )[0]
        label = str(class_id).rjust(2, "0")
        fine_grained_acc[label] = str(np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2)).rjust(5, " ")
    # Old accuracy
    idxes = np.where(y_true < nb_old)[0]
    all_acc["old"] = ( 0  if len(idxes) == 0 else np.around( (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2  )   )
    
    # New accuracy
    idxes = np.where(y_true >= nb_old)[0]
    all_acc["new"] = (0  if len(idxes) == 0 else np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2   ) )

    # Harmonic mean of old and new accuracy
    all_acc["harmonic"] = np.around( 2 * all_acc["old"] * all_acc["new"] / (all_acc["old"] + all_acc["new"]), decimals=2  )
    return all_acc,fine_grained_acc,cross_acc


def split_images_labels(imgs):
    # split trainset.imgs in ImageFolder
    images = []
    labels = []
    for item in imgs:
        images.append(item[0])
        labels.append(item[1])

    return np.array(images), np.array(labels)

def get_attribute(dic,name,default):
    if name in dic:
        return dic[name]
    else:
        print(name, 'not in args, set to', default, ' as default')
        return default



