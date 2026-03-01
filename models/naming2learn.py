import logging
import numpy as np
import torch
from torch import nn
from torch.serialization import load
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import N2L
from models.base import BaseLearner
from utils.toolkit import get_attribute,generate_mixture_weights

import random
random.seed(1993)
np.random.seed(1993)
import copy

class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args=args

        self._train_transformer=False
        self._network = N2L(args)
        
        self.batch_size= get_attribute(args,"batch_size", 48)
        self.frozen_layers=  get_attribute(args,"frozen_layers", None)
        self._known_classes = 0
        self.R = None
        if self.args["expand"]:
            self.expansion_layer = nn.Sequential(
                nn.Linear(512, self.args["expand"], bias=False, dtype=torch.float),
                nn.ReLU()
                ).to(self._device)
            self.feature_dim_expand = int(self.args["expand"])
        else :
            self.feature_dim_expand = self.feature_dim

 
    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))
        train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),
            source="train", mode="train",aug=1)
        self.train_dataset=train_dataset
        self.data_manager=data_manager
        self._network.to(self._device)
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=8)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=8)
        
        self._network.update_task()
        self.train(self.train_loader)
        
    def backup_matrix(self):
        self.auto_cor_backup = copy.deepcopy(self.auto_cor) 
        self.crs_cor_backup = copy.deepcopy(self.crs_cor)

    def reset_matrix(self):
        self.auto_cor = copy.deepcopy(self.auto_cor_backup) 
        self.crs_cor = copy.deepcopy(self.crs_cor_backup)

    def svd_torch(self,X,variance_threshold=0.75):

        X_centered = X - X.mean(dim=0)
        
        _,eigenvalues,eigenvectors=torch.linalg.svd(X_centered, full_matrices=True)
        eigenvectors = eigenvectors.T

        sorted_idx = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        for index, value in enumerate(eigenvalues):
            if value < variance_threshold:
                break
        components = eigenvectors[:, :index+1]

        return components.shape[1], components

 
    def init_adapter_refine (self,dim):
        if self._cur_task == 0:


            self._network.analytic_adaptor_refine = nn.Linear(dim, self._total_classes, bias=False).to(self._device)
            self.auto_cor_refine = torch.zeros(dim, dim).to(self._device)
            self.crs_cor_refine = torch.zeros(dim, self._total_classes).to(self._device)
        else :

            self._network.analytic_adaptor_refine = nn.Linear(dim, self._total_classes-self._known_classes, bias=False).to(self._device)
            self.auto_cor_refine = torch.zeros(dim, dim).to(self._device)
            self.crs_cor_refine = torch.zeros(dim, self._total_classes-self._known_classes).to(self._device)
    def train(self, train_loader):
        self._network.to(self._device)
        self._network.eval()

        class_to_label=self.data_manager._class_to_label
        current_labels=class_to_label[self._known_classes:self._total_classes] 
        
        
        templates=self.data_manager._data_to_prompt[0]
        
        texts_current=[templates.format(inst) for inst in current_labels]
        texts_current = self._network.tokenizer(texts_current).to(self._device)
        text_features=self._network.model.encode_text(texts_current)


        text_features_raw = text_features / text_features.norm(dim=-1, keepdim=True)

        if self._cur_task == 0:
            self._network.analytic_adaptor = nn.Linear(self.feature_dim_expand, self._total_classes, bias=False).to(self._device)
            self.auto_cor = torch.zeros(self.feature_dim_expand, self.feature_dim_expand).to(self._device)
            self.crs_cor = torch.zeros(self.feature_dim_expand, self._total_classes).to(self._device)
            
        else :
            current_classes = self.data_manager.get_task_size(self._cur_task)
            self.crs_cor = torch.cat([self.crs_cor, torch.zeros(self.feature_dim_expand, current_classes).to(self._device)], dim=1)

        self.init_adapter_refine(self.feature_dim)
        epochs = self.args["epochs"] + 1
        pca = self.args["pca"]
        self.backup_matrix()
        for epoch in range(epochs):
            self.reset_matrix()


            M_refine = None
            with torch.no_grad():
                if epoch == 0 :
                    train_features_all = []

                    for i, (_,images,images_aug, target_gt) in enumerate(train_loader):
                        images = images.to(self._device)
                        train_features = self._network.model.encode_image(images)
                        train_features_all.append(train_features)

                    train_features_all = torch.cat(train_features_all,dim=0)


                
                train_features = copy.deepcopy(train_features_all)


                if self.args["expand"]:
                    train_features_expand = self.expansion_layer(train_features)
                else :
                    train_features_expand = train_features

                image_features_raw = train_features / train_features.norm(dim=-1, keepdim=True) 

                
                if epoch == 0 :

                        
                    self.feature_dim_pca,basse = self.svd_torch(train_features, pca)
                    self.pca_layer = nn.Linear(self.feature_dim, self.feature_dim_pca, bias=False).to(self._device)
                    self.pca_layer.weight = torch.nn.parameter.Parameter(basse.T)
                    train_features_pca = self.pca_layer(train_features- train_features.mean(dim=0))
                    
                    logits_raw = 100 * (image_features_raw  @text_features_raw.T).detach().clone()
                    #logits_raw_zs = logits_raw
                    
                    
                else :
                    logits_raw = self._network.analytic_adaptor_refine(train_features_pca)#[:,self._known_classes:self._total_classes]
                                    

                self.init_adapter_refine(self.feature_dim_pca)
                

                target = logits_raw.argmax(dim=1) + self._known_classes


                prob = F.softmax(logits_raw, dim=-1)
                entropy = - torch.sum(prob * torch.log(prob),dim=-1)


                index = [] 
                value = []
                class_indices_all = []
                class_num = []
                for cls in range(self._known_classes,self._total_classes):
                    class_indices = torch.where(target == cls)[0]
                    if len(class_indices)>0:
                        class_indices_all.append(class_indices)
                        class_num.append(len(class_indices))
                        class_weights = entropy[class_indices]

                        sorted_indices = torch.argsort(class_weights, descending=False)

                        gaussian_weights = generate_mixture_weights(len(class_indices),std1 = self.args["gau_std"],min=self.args["gau_min"], device=self._device)

                        sorted_gaussian_weights = torch.sort(gaussian_weights, descending=True).values

                        index.append(class_indices[sorted_indices])
                        value.append(sorted_gaussian_weights)
                        
                index = torch.cat(index)
                value = torch.cat(value)

                m_matrix = torch.ones(logits_raw.shape[0]).to(self._device)
                m_matrix_refine = torch.ones(logits_raw.shape[0]).to(self._device)
                
                m_matrix[index] = value

                for cls in range(len(class_num)):
                    #print(logits_raw.shape[0] / (class_num[cls]*len(class_num)))
                    m_matrix[class_indices_all[cls]] = m_matrix[class_indices_all[cls]] * (logits_raw.shape[0]) / (class_num[cls]*len(class_num))
                    m_matrix_refine[class_indices_all[cls]] = m_matrix_refine[class_indices_all[cls]] * (logits_raw.shape[0]) / (class_num[cls]*len(class_num))

                M = torch.diag(m_matrix)
                M_refine = torch.diag(m_matrix_refine)




                train_labels_one_hot = F.one_hot(target, self._total_classes).float()

                if epoch == epochs-1:
                    self.auto_cor += torch.t(train_features_expand) @ M @ train_features_expand

                    self.crs_cor += torch.t(train_features_expand) @ M @ (train_labels_one_hot)

                self.auto_cor_refine += torch.t(train_features_pca) @ M_refine @ train_features_pca
                self.crs_cor_refine += torch.t(train_features_pca) @ M_refine @ (train_labels_one_hot[:,self._known_classes:self._total_classes])
                
            if epoch == epochs-1:
                self.R = np.mat(self.auto_cor.cpu().numpy() + self.args["regularization"] * np.eye(train_features_expand.size(1))).I
                self.R = torch.tensor(self.R).float().to(self._device)
                Delta = self.R @ self.crs_cor

                self._network.analytic_adaptor.weight = torch.nn.parameter.Parameter(torch.t(1.0 * Delta.float()))
            self.R_refine = np.mat(self.auto_cor_refine.cpu().numpy() + self.args["regularization"] * np.eye(train_features_pca.size(1))).I
            self.R_refine = torch.tensor(self.R_refine).float().to(self._device)

            Delta_refine = self.R_refine @ self.crs_cor_refine

            self._network.analytic_adaptor_refine.weight = torch.nn.parameter.Parameter(torch.t(1.0 * Delta_refine.float()))



    def eval_task(self):

        y_pred_fusion,y_pred_wo_fusion, y_true = self._eval_cnn(self.test_loader)
        cnn_accy_fusion = self._evaluate(y_pred_fusion, y_true)
        cnn_accy_wo_fusion = self._evaluate(y_pred_wo_fusion, y_true)

        return cnn_accy_fusion,cnn_accy_wo_fusion



    def _eval_cnn(self, loader):
        self._network.to(self._device)
        self._network.eval()
        class_to_label=self.data_manager._class_to_label
        templates=self.data_manager._data_to_prompt
        total_labels=class_to_label[:self._total_classes] # mask all known classes
        text_features = []

            
        with torch.no_grad():
            for l in total_labels:
                texts = [t.format(l) for t in templates]
                texts = self._network.tokenizer(texts).cuda()
                class_embeddings = self._network.model.encode_text(texts)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embeddings = class_embeddings.mean(dim=0)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                
                text_features.append(class_embeddings)
            text_features = torch.stack(text_features, dim=0)
        text_features = text_features.to(self._device)

        y_pred_fusion, y_true = [], []
        y_pred_wo_fusion = []
        for i, (_, inputs, targets) in enumerate(loader):

            inputs = inputs.to(self._device)
            with torch.no_grad():

                image_features = self._network.model.encode_image(inputs)
                image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)

                zero_shot_logit = 100. * image_features_norm @ text_features.T
                zero_shot_logit = F.softmax(zero_shot_logit, dim=-1)

                if self.args["expand"]:
                    image_features = self.expansion_layer(image_features)
                adaptor_logit = self._network.analytic_adaptor(image_features)
                logit = (1-self.args["fusion_weight"]) * zero_shot_logit+ self.args["fusion_weight"] * adaptor_logit

            predicts_wo_fusion = torch.topk(  adaptor_logit, k=self.topk, dim=1, largest=True, sorted=True)[  1     ] 
            predicts_fusion = torch.topk(  logit, k=self.topk, dim=1, largest=True, sorted=True)[  1     ]  # [bs, topk]
            y_pred_wo_fusion.append(predicts_wo_fusion.cpu().numpy())
            y_pred_fusion.append(predicts_fusion.cpu().numpy())
            y_true.append(targets.cpu().numpy())
        

        return np.concatenate(y_pred_fusion),np.concatenate(y_pred_wo_fusion), np.concatenate(y_true)  # [N, topk] 
