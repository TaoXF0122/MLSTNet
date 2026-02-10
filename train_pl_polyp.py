from typing import Optional
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
import copy
from pytorch_lightning.utilities.types import EVAL_DATALOADERS, STEP_OUTPUT
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from tqdm import tqdm
from metric import ROCMetric05, PD_FA
import pytorch_lightning as pl
import yaml
import random
from pytorch_lightning import callbacks
from pytorch_lightning.accelerators import accelerator
from pytorch_lightning.core.hooks import CheckpointHooks
from pytorch_lightning.callbacks import ModelCheckpoint,DeviceStatsMonitor,EarlyStopping,LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.loggers import TensorBoardLogger
from argparse import Namespace
from data_polyp import get_trainloader,get_testloader
from torch.utils.data import DataLoader
from loss import *
from torchvision.utils import save_image
import  cv2
output_dir = 'logs'
version_name='Baseline'
logger = TensorBoardLogger(name='vivim_polyp',save_dir = output_dir )
import matplotlib.pyplot as plt
import math
import misc2
import torchmetrics
from modeling.segformer import Vivim
from modeling.vivim import Vivim
from modeling.sandDNA import DNANet
from loss import distance_loss
from poloy_metrics import *
from modeling.utils import JointEdgeSegLoss

def structure_loss(pred, mask):
    pred = torch.sigmoid(pred)
    pred, _ = torch.max(pred, dim=0, keepdim=True)
    mask = mask.sum(dim=0, keepdim=True)
    mask = torch.clamp(mask, max=1.0)
    x = pred.max()
    smooth = 0.001
    intersection = pred * mask
    loss = (intersection.sum() + smooth) / (pred.sum() + mask.sum() - intersection.sum() + smooth)
    loss = 1 - loss.mean()
    return loss

class CoolSystem(pl.LightningModule):
    
    def __init__(self, hparams):
        super(CoolSystem, self).__init__()

        self.params = hparams
        self.epochs = self.params.epochs
        self.save_path='/path/to/save/results/'
        self.data_root=self.params.data_root
        self.initlr = self.params.initlr
        self.train_batchsize = self.params.train_bs
        self.val_batchsize = self.params.val_bs

        #Train setting
        self.initlr = self.params.initlr #initial learning
        self.weight_decay = self.params.weight_decay #optimizers weight decay
        self.crop_size = self.params.crop_size #random crop size
        self.num_workers = self.params.num_workers
        self.epochs = self.params.epochs
        self.shift_length = self.params.shift_length
        self.val_aug = self.params.val_aug
        self.with_edge = self.params.with_edge

        self.gts = []
        self.preds = []

        self.nFrames = 7
        self.upscale_factor = 1
        self.data_augmentation = True

        self.criterion = JointEdgeSegLoss(classes=2) if self.with_edge else structure_loss

        self.model = Vivim(with_edge=self.with_edge)
        self.save_hyperparameters()
        

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.initlr,betas=[0.9,0.999])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=self.initlr * 0.01)
        return [optimizer], [scheduler]


    def init_weight(self,ckpt_path=None):
        print('init')
        if ckpt_path:
            checkpoint = torch.load(ckpt_path)
            print(checkpoint.keys())
            checkpoint_model = checkpoint
            state_dict = self.model.state_dict()
            checkpoint_model = {k: v for k, v in checkpoint_model.items() if k in state_dict.keys()}
            print(checkpoint_model.keys())
            state_dict.update(checkpoint_model)
            
            self.model.load_state_dict(checkpoint_model, strict=False) 


    def evaluate_one_img(self, pred, gt):


        dice = misc2.dice(pred, gt)
        specificity = misc2.specificity(pred, gt)
        jaccard = misc2.jaccard(pred, gt)
        precision = misc2.precision(pred, gt)
        recall = misc2.recall(pred, gt)
        f_measure = misc2.fscore(pred, gt)

        return dice, specificity, precision, recall, f_measure, jaccard



    def training_step(self, batch, batch_idx):
        self.model.train()
        neigbor, target = batch
        target = target.cuda()
        neigbor = neigbor.cuda()
        bz, nf, nc, h, w = target.shape
        if not self.with_edge:
            pred = self.model(neigbor)
            target = target.reshape(bz*nf,nc,h,w)
            filename = "{}.png".format(batch_idx)
            loss = self.criterion(pred[self.nFrames//2::self.nFrames], target[self.nFrames//2::self.nFrames])
        else:
            pred,e0 = self.model(neigbor)
            target = target.reshape(bz*nf,nc,h,w)
            loss = self.criterion((pred[self.nFrames//2::self.nFrames], e0[self.nFrames//2::self.nFrames]), (target[self.nFrames//2::self.nFrames], edge_gt[self.nFrames//2::self.nFrames]))
        save_state_dict = self.model.state_dict()
        torch.save(save_state_dict, os.path.join('/path/to/save/pre-model', "pre-model.pth"))
        self.log("train_loss",loss,prog_bar=True)
        return {"loss":loss}


    def on_validation_epoch_end(self):
        eval_05 = PD_FA()
        ROC_05 = ROCMetric05(nclass=1, bins=100)

        for pred, gt in zip(self.preds, self.gts):
            ROC_05.update(pred, gt)

        ture_positive_rate, false_positive_rate, recall, precision, FP, F1_score = ROC_05.get()
        print(ture_positive_rate)
        print(false_positive_rate)
        print(recall)
        print(precision)

    def validation_step(self,batch,batch_idx):

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # test
        # self.model.load_state_dict(torch.load('/path/to/save/pre-model/pre-model.pth', map_location=device))

        self.model.eval()
        neigbor = batch
        neigbor = neigbor.permute(0, 1, 2, 3, 4)
        if not self.with_edge:
            samples = self.model(neigbor)
        else:
            samples = self.model(neigbor)
        samples = samples[self.nFrames//2::self.nFrames]
        pred = samples.cpu()
        predsss = np.squeeze(pred)
        predsss = np.array(predsss > 10).astype('int64')*255
        predsss = np.uint8(predsss)
        img = Image.fromarray(predsss)
        img = img.resize((640,512),Image.NEAREST)
        filename = "{:06d}.png".format(batch_idx)
        img.save(os.path.join(self.save_path, filename))


    def train_dataloader(self):
        train_loader = get_trainloader(self.data_root, batchsize=self.train_batchsize, trainsize=self.crop_size)
        return train_loader
    
    def val_dataloader(self):
        val_loader = get_testloader(self.data_root, batchsize=self.val_batchsize, trainsize=self.crop_size)
        return val_loader  


def main():
    RESUME = False
    resume_checkpoint_path = r'/home/yijun/project/ultra/logs/uentm_polyp/version_2/checkpoints/ultra-epoch.ckpt'
    if RESUME == False:
        resume_checkpoint_path =None
    args={
    'epochs': 80,  #datasetsw
    'data_root':'/path/to/dataset/',
    'train_bs':2,
    'test_bs':2,
    'val_bs':1,
    'initlr':1e-4,
    'weight_decay':0.01,
    'crop_size':512,
    'num_workers':8,
    'shift_length':32,
    'val_aug':False,
    'with_edge':False,
    'seed': 1234
    }
    torch.manual_seed(args['seed'])
    random.seed(args['seed'])
    np.random.seed(args['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args['seed'])
    torch.backends.cudnn.benchmark = True
    hparams = Namespace(**args)
    model = CoolSystem(hparams)
    checkpoint_callback = ModelCheckpoint(
    monitor='Dice',
    filename='ultra-epoch{epoch:02d}-Dice-{Dice:.4f}-Jaccard-{Jaccard:.4f}',
    auto_insert_metric_name=False,   
    every_n_epochs=1,
    save_top_k=1,
    mode = "max",
    save_last=True
    )
    lr_monitor_callback = LearningRateMonitor(logging_interval='step')
    trainer = pl.Trainer(
        check_val_every_n_epoch=99,
        max_epochs=hparams.epochs,
        accelerator='gpu',
        devices=1,
        precision=32,
        logger=logger,
        strategy="auto",
        enable_progress_bar=True,
        log_every_n_steps=5,
        callbacks = [checkpoint_callback,lr_monitor_callback]
    ) 


    trainer.fit(model,ckpt_path=resume_checkpoint_path)

    # val & test
    # val_path=r'/home/yijun/project/ultra/logs/uentm_polyp/version_60/checkpoints/ultra-epoch.ckpt'
    # trainer.validate(model)

if __name__ == '__main__':
	#your code
    main()
