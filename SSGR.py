import torch
from torch import nn, optim 
from torch.autograd import Variable 
import os 
os.environ['KMP_DUPLICATE_LIB_OK']='True' 
from utils import * 
# get_ipython().run_line_magic('matplotlib', 'inline')
import numpy as np 
import scipy.io as scio
import matplotlib.pyplot as plt 
import scipy.io
from scipy.io import savemat
import math
import time
from model1 import *
import torch.nn.functional as F 
import random


stride =1
subspace = 10
max_iter   = 10
EPOCH      = 151
BATCH_SIZE = 48
lr_real  = 0.004
gamma = 0.0005


'''  Pavia   '''
training_size=32
sf = 8
data2 = 'paviaU'
[HRHSI,R] = dataset_input(data2,sf)
HRHSI = HRHSI[:,0:256,0:256]
mat  = sio.loadmat(r'.\data\Pavia_HSI.mat')


'''  CAVE '''
# training_size=32
# sf = 16
# data2 = 'superballs'
# [HRHSI,R] = dataset_input(data2,sf)
# mat  = sio.loadmat(r'.\data\Pavia_HSI.mat')



HSI0 = mat['unregisHsi']
HSI0 = np.transpose(HSI0,(2,0,1)) 
SNRh = 350
sigh = np.sqrt(np.sum(HSI0**2)/(10**(SNRh/10))/(HSI0.shape[0]*HSI0.shape[1]*HSI0.shape[2]))
HSI0 = HSI0+sigh*np.random.randn(HSI0.shape[0],HSI0.shape[1],HSI0.shape[2])

MSI0 = np.tensordot(R,  HRHSI, axes=([1], [0])) 
SNRh = 350
sigm = np.sqrt(np.sum(MSI0**2)/(10**(SNRh/10))/(MSI0.shape[0]*MSI0.shape[1]*MSI0.shape[2]))
MSI0 = MSI0+sigm*np.random.randn(MSI0.shape[0],MSI0.shape[1],MSI0.shape[2])

MSI_down = MSI0[:,0::sf,0::sf]

HSI3 = HSI0.reshape(HSI0.shape[0],-1)
U,S,V= np.linalg.svd(np.dot(HSI3,HSI3.T))
Dic  = U[:,0:subspace]


class Spectral_net_conv(nn.Module): 
    def __init__(self,h,H):
        super(Spectral_net_conv, self).__init__()
        self.conv1 = torch.nn.Conv2d(h, 3*h, kernel_size=5, padding=2)   # The size needs to be appropriately tuned.
        self.conv2 = torch.nn.Conv2d(4*h, H, kernel_size=3, padding=1)   # CAVE (size=7,padding=3)
        self.conv3 = torch.nn.Conv2d(5*h, H, kernel_size=7, padding=3)
        self.pooling = torch.nn.MaxPool2d(2)  # 最大池化
        self.upconv = nn.ConvTranspose2d(4*h, H, kernel_size=8, stride=2, padding=3)


    def forward(self, x):
        x1 = torch.sin(self.conv1(x))
        x2 = torch.cat([x,x1],1)
        x3 = self.conv2(x2)
        # x3 = self.pooling(x3)
        # x4 = self.upconv(x3)
        # x3 = torch.cat([x2,x3],1)
        # x3 = self.conv3(x3)
        return x3
    
    

Spec_model  = Spectral_net_conv(MSI0.shape[0], subspace).cuda() 
optimizer   = optim.Adam(Spec_model.parameters(), lr=lr_real, weight_decay=10e-8) 



loss_func   = nn.MSELoss()


HRHSI  = torch.tensor(HRHSI)
HRHSI  = HRHSI.permute(1,2,0)
HSI_show   = torch.tensor(HSI0)
HSI_show   = HSI_show.permute(1,2,0)


augument=[0,1]

HSI_aug=[]
HSI_aug.append(HSI0)  
MSI_aug=[]
MSI_aug.append(MSI0)

for iter in range(max_iter):
    
    train_hs = []
    train_ms = []

    for j in range(len(HSI_aug)):
        HSI    = HSI_aug[j]        
        HSA    = np.tensordot(Dic.T,  HSI, axes=([1], [0]))
        MSI    = MSI_aug[j] 
        MSI_BS = Downsample(MSI,sf)           
        for j in range(0, HSI.shape[1]-training_size+1, stride): 
            for k in range(0, HSI.shape[2]-training_size+1, stride):
            
                temp_hs = HSA[:,j:j+training_size, k:k+training_size]
                temp_ms = MSI_BS[:,j:j+training_size, k:k+training_size]
            
                train_hs.append(temp_hs)
                train_ms.append(temp_ms)
            
    train_hs=torch.Tensor(train_hs)   
    train_ms=torch.Tensor(train_ms)
    #print(train_hs.shape, train_ms.shape)
    train_data=HSI_MSI_Data_Ours(train_hs,train_ms)
    train_loader = data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True)
    
    for epoch in range(EPOCH): 
        for step1, (a1, a2) in enumerate(train_loader): 
            Spec_model.train()
            output = Spec_model(a2.cuda()) 
            loss = loss_func(output, a1.cuda())+gamma*spectral_smoooth_loss(output)
            optimizer.zero_grad()           
            loss.backward()               
            optimizer.step() 
    
        Spec_model.eval()
        
    MSI_up = torch.tensor(MSI0.astype(np.float32))
    MSI_up = MSI_up.unsqueeze(0)
    MSI_up = Spec_model(MSI_up.cuda())
    MSI_up = MSI_up.squeeze()
    MSI_up = MSI_up.cpu().detach().numpy()
    Targ_X = np.tensordot(Dic, MSI_up, axes=([1], [0]))
    
    HSI_regis = Downsample(Targ_X,sf)
    HSI_aug.append(HSI_regis)
    MSI_aug.append(MSI0)
    
    
    RHSI = torch.tensor(MSI_down.astype(np.float32))
    RHSI1 = RHSI.unsqueeze(0)
    RHSI = Spec_model(RHSI1.cuda())
    RHSI = RHSI.squeeze()
    RHSI = RHSI.cpu().detach().numpy()
    RHSI = np.tensordot(Dic, RHSI, axes=([1], [0]))
    RHSI = np.transpose(RHSI,(1,2,0))
    
    # HSI3 = HSI0.reshape(HSI_regis.shape[0],-1)
    # U,S,V= np.linalg.svd(np.dot(HSI3,HSI3.T))
    # Dic  = U[:,0:subspace]
    
    # HSI0   = Regis_model(torch.tensor(HSI0.astype(np.float32)).cuda())
    # loss1  = loss_func(HSI0, torch.tensor(HSI_regis.astype(np.float32)).cuda())
    # optimizer1.zero_grad()           
    # loss1.backward()               
    # optimizer1.step() 
    # HSI0 = HSI0.cpu().detach().numpy()
    
    
    if iter % 1 == 0:
        Targ_X1 = np.transpose(Targ_X,(1,2,0))
        
        
        HRHSI1  = HRHSI.cpu().detach().numpy()
        sum_loss,psnr_=metrics.rmse1(np.clip(Targ_X1,0,1),HRHSI1)
        print(epoch,loss,psnr_)
        
        # bands = [10,20,30]
        # plt.figure(figsize=(11,33))
        # plt.subplot(121)
        # true_hsi = HSI_show[:,:,bands].cpu().detach().numpy()
        # plt.imshow(true_hsi)
        # #plt.title('True HSI')
        
        # plt.subplot(122)
        # true_hsi = Targ_X1[:,:,bands]
        # plt.imshow(true_hsi)
        # #plt.title('Recovered HSI')
        # plt.show()    
        
savemat("RHSI_CNN.mat", {'RHSI_CNN': Targ_X1})
savemat("RHSI.mat", {'RHSI': RHSI})

"""count the FLOPs and parameters"""
from thop import profile
flops, params = profile(Spec_model, inputs=RHSI1.unsqueeze(0).cuda())
gflops = flops / 1e9  
params_million = params / 1e6  
print(f"Total FLOPs: {gflops:.4f} GFLOPs") 
print(f"Total Parameters: {params_million:.4f} M")