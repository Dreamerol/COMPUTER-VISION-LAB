import torch
import numpy as np
import torch.nn as nn

Sy = [[-1, 0 ,1], [-2, 0 , 2], [-1, 0 ,1]]
Sx = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]

def applyFilter(Sx, Sy, image):
    gradient_X = torch.zeros(image.shape)
    gradient_Y = torch.zeros(image.shape)

    for i in range(len(image)-3):
        for j in range(len(image[0])-3):
            gradient_X[i][j] = image[i:i+2, j:j+2]*Sx        
            gradient_Y[i][j] = image[i:i+2, j:j+2]*Sy    
    return gradient_X, gradient_Y

def SSIM(old_im, new_im): # structural similarity index measure - it gives us the similarity score of
                # two images based on their features such as luminance, contrast and structure 
    '''
    If we want to find the relation between two variables we can apply the formula
    2AB + c/(A^2 + B^2) -> so if they have close//similar values their similarity score will
    reach ~ 1 -> in the losss we want to add (1 - similarity_score) -> so if we find - A and B 
    to be similar the loss would be minimal 
    '''

    brigtness_old = 0.299*old_im[0, :, :] + 0.587*old_im[1, :, :] + 0.114*old_im[2, :, :]
    brigtness_new = 0.299*new_im[0, :, :] + 0.587*new_im[1, :, :] + 0.114*new_im[2, :, :]
    m_old = torch.mean(brigtness_old)
    m_new = torch.mean(brigtness_new)

    dev_old = torch.sum((brigtness_old - m_old)**2)
    dev_new = torch.sum((brigtness_new - m_new)**2)

    dev_old_new = torch.sum((brigtness_old - m_old)*(brigtness_new - m_new))
    c1 = c2 = 3
    SSIM = (2*m_old*m_new +c1)/(m_old**2 + m_new**2 + c1)*(2*dev_old_new +c2)/(dev_old**2 + dev_new**2 + c1)
    return SSIM

def EdgeLoss(im_predicted, im_real):
    Gx_real, Gy_real = applyFilter(Sx, Sy, im_real)
    Gx_pred, Gy_pred = applyFilter(Sx, Sy, im_predicted)
    return torch.sum(torch.abs((Gx_real - Gx_pred))) + torch.sum(torch.abs((Gy_real - Gy_pred))) 
'''
We can train on multiple losses  -> the computation Pytorch graph just combines the few branches responsible
for each of the losses function and keeps information for their sum if our LOSS function consists of few losses
functions/the branches/ -> so when we decide to backpropagate  it will traverse thos branches backwards and find
the derivatives
'''
def Loss(l1,l2,l3,x,y):
    mse = torch.nn.MSELoss()
    loss_mse = mse(x, y)
    return l1*loss_mse()+ l2*EdgeLoss(x,y) + l3*SSIM(x, y)

optimizer =  nn.ADAM()
loss = Loss()
loss.backward()
optimizer.step()