import numpy as np
from glob import glob
#from tqdm import tqdm_notebook as tqdm
from tqdm.notebook import tqdm
from sklearn.metrics import confusion_matrix
import random
import time
import itertools
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torch.optim as optim
import torch.optim.lr_scheduler
import torch.nn.init
import logging
from utils import *
from torch.autograd import Variable
from IPython.display import clear_output
from model.vitcross_seg_modeling import VisionTransformer as ViT_seg
from model.vitcross_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from datetime import datetime

try:
    from urllib.request import URLopener
except ImportError:
    from urllib import URLopener
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from pynvml import *

import os



path = "model/vit_checkpoint/imagenet21k/ViT-B_16.npz"
path = os.path.abspath(path)
print("解析后的路径:", path)
print("File exists:", os.path.exists(path))



# 配置日志
log_dir = './logs/'+DATASET
current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
# 确保日志目录存在
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# 配置日志
logging.basicConfig(
    filename=log_dir + current_time + '.log',
    format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
    level=logging.INFO,
    filemode='a',
    datefmt='%Y-%m-%d %I:%M:%S %p'
)
logging.info(f'********************start train!********************')


nvmlInit()
handle = nvmlDeviceGetHandleByIndex(int(os.environ["CUDA_VISIBLE_DEVICES"]))
print("Device :", nvmlDeviceGetName(handle))

config_vit = CONFIGS_ViT_seg['R50-ViT-B_16']
config_vit.n_classes = 6
config_vit.n_skip = 3
config_vit.patches.grid = (int(256 / 16), int(256 / 16))
net = ViT_seg(config_vit, img_size=256, num_classes=6).cuda()

weights = np.load(config_vit.pretrained_path)
# print(weights.files)  # 输出存储的 key

net.load_from(weights=np.load(config_vit.pretrained_path))

params = 0
for name, param in net.named_parameters():
    params += param.nelement()
print(params)
# Load the datasets

print("training : ", train_ids)
print("testing : ", test_ids)
print("BATCH_SIZE: ", BATCH_SIZE)
print("Stride Size: ", Stride_Size)
logging.info(f'training {train_ids}, testing: {test_ids},BATCH_SIZE:{BATCH_SIZE}, Stride Size:{Stride_Size}')
train_set = ISPRS_dataset(train_ids, cache=CACHE)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE)

base_lr = 0.01
params_dict = dict(net.named_parameters())
params = []
for key, value in params_dict.items():
    if '_D' in key:
        # Decoder weights are trained at the nominal learning rate
        params += [{'params':[value],'lr': base_lr}]
    else:
        # Encoder weights are trained at lr / 2 (we have VGG-16 weights as initialization)
        params += [{'params':[value],'lr': base_lr / 2}]

optimizer = optim.SGD(net.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0005)
# We define the scheduler
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [25, 35, 45], gamma=0.1)


def test(net, test_ids, all=False, stride=WINDOW_SIZE[0], batch_size=BATCH_SIZE, window_size=WINDOW_SIZE):
    # Use the network on the test set
    ## Potsdam
    if DATASET == 'Potsdam':
        test_images = (1 / 255 * np.asarray(io.imread(DATA_FOLDER.format(id))[:, :, :3], dtype='float32') for id in test_ids)
        # test_images = (1 / 255 * np.asarray(io.imread(DATA_FOLDER.format(id))[:, :, (3, 0, 1, 2)][:, :, :3], dtype='float32') for id in test_ids)
    ## Vaihingen
    else:
        test_images = (1 / 255 * np.asarray(io.imread(DATA_FOLDER.format(id)), dtype='float32') for id in test_ids)
    test_dsms = (np.asarray(io.imread(DSM_FOLDER.format(id)), dtype='float32') for id in test_ids)
    test_labels = (np.asarray(io.imread(LABEL_FOLDER.format(id)), dtype='uint8') for id in test_ids)
    eroded_labels = (convert_from_color(io.imread(ERODED_FOLDER.format(id))) for id in test_ids)
    all_preds = []
    all_gts = []

    # Switch the network to inference mode
    with torch.no_grad():
        for img, dsm, gt, gt_e in tqdm(zip(test_images, test_dsms, test_labels, eroded_labels), total=len(test_ids), leave=False):
            pred = np.zeros(img.shape[:2] + (N_CLASSES,))

            total = count_sliding_window(img, step=stride, window_size=window_size) // batch_size
            for i, coords in enumerate(
                    tqdm(grouper(batch_size, sliding_window(img, step=stride, window_size=window_size)), total=total,
                        leave=False)):
                # Build the tensor
                image_patches = [np.copy(img[x:x + w, y:y + h]).transpose((2, 0, 1)) for x, y, w, h in coords]
                image_patches = np.asarray(image_patches)
                image_patches = Variable(torch.from_numpy(image_patches).cuda(), volatile=True)

                min = np.min(dsm)
                max = np.max(dsm)
                dsm = (dsm - min) / (max - min)
                dsm_patches = [np.copy(dsm[x:x + w, y:y + h]) for x, y, w, h in coords]
                dsm_patches = np.asarray(dsm_patches)
                dsm_patches = Variable(torch.from_numpy(dsm_patches).cuda(), volatile=True)

                # Do the inference
                outs = net(image_patches, dsm_patches)
                outs = outs.data.cpu().numpy()

                # Fill in the results array
                for out, (x, y, w, h) in zip(outs, coords):
                    out = out.transpose((1, 2, 0))
                    pred[x:x + w, y:y + h] += out
                del (outs)

            pred = np.argmax(pred, axis=-1)
            all_preds.append(pred)
            all_gts.append(gt_e)
            clear_output()
            
    accuracy, MIoU, MF1, Kappa = metrics(np.concatenate([p.ravel() for p in all_preds]),
                       np.concatenate([p.ravel() for p in all_gts]).ravel())
    print("Acc: ", accuracy)
    print("\n mIoU: ", MIoU)
    print("\n mF1: ", MF1)
    print("\n Kappa: ", Kappa)
    logging.info('Acc: %.4f', accuracy)
    logging.info('mIoU: %.4f', MIoU)
    logging.info('mF1: %.4f', MF1)
    logging.info('Kappa: %.4f', Kappa)

    if all:
        return accuracy, MIoU, MF1, Kappa, all_preds, all_gts
    else:
        return accuracy, MIoU, MF1, Kappa


def train(net, optimizer, epochs, scheduler=None, weights=WEIGHTS, save_epoch=1):
    losses = np.zeros(1000000)
    mean_losses = np.zeros(100000000)
    weights = weights.cuda()

    criterion = nn.NLLLoss2d(weight=weights)
    iter_ = 0
    acc_best = 90.0
    mIou_best = 0.0
    mF1_best = 0.0
    Kappa_best = 0.0
    best_epoch = 0

    for e in range(1, epochs + 1):
        if scheduler is not None:
            scheduler.step()
        net.train()
        for batch_idx, (data, dsm, target) in enumerate(train_loader):
            data, dsm, target = Variable(data.cuda()), Variable(dsm.cuda()), Variable(target.cuda())
            optimizer.zero_grad()
            output = net(data, dsm)
            loss = CrossEntropy2d(output, target, weight=weights)
            loss.backward()
            optimizer.step()

            losses[iter_] = loss.data
            mean_losses[iter_] = np.mean(losses[max(0, iter_ - 100):iter_])

            if iter_ % 100 == 0:
                clear_output()
                rgb = np.asarray(255 * np.transpose(data.data.cpu().numpy()[0], (1, 2, 0)), dtype='uint8')
                pred = np.argmax(output.data.cpu().numpy()[0], axis=0)
                gt = target.data.cpu().numpy()[0]
                print('Train (epoch {}/{}) [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tAccuracy: {}'.format(
                    e, epochs, batch_idx, len(train_loader),
                    100. * batch_idx / len(train_loader), loss.data, accuracy(pred, gt)))
                logging.info(f'Train (epoch {e}/{epochs}) [{batch_idx}/{len(train_loader)} ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: '
                             f'{loss.data:.6f}\tAccuracy: {accuracy(pred, gt):.4f}')
                # 记录日志

            iter_ += 1

            del (data, target, loss)

            # # if e % save_epoch == 0:
            # if iter_ % 500 == 0:

        # 每轮进行一次test
        net.eval()
        acc, mIou, mF1, Kappa = test(net, test_ids, all=False, stride=Stride_Size)
        net.train()
        if acc > acc_best:
            # 定义结果保存路径
            results_path = './result/'+DATASET
            # 更新参数
            acc_best = acc
            mIou_best = mIou
            mF1_best = mF1
            Kappa_best = Kappa
            best_epoch = e
            # 检查路径是否存在，如果不存在，则创建
            if not os.path.exists(results_path):
                os.makedirs(results_path)
            # 现在可以安全地保存模型
            torch.save(net.state_dict(), os.path.join(results_path, 'segnet256_epoch{}_{}.pth'.format(e, acc)))
            print(f"New Best Model Saved! Epoch: {best_epoch} | Acc: {acc:.4f}, "
                  f"mIoU: {mIou_best:.4f}, MF1: {mF1_best:.4f}, Kappa: {Kappa_best:.4f}")
            logging.info(f'New Best Model Saved! Epoch: {best_epoch} | Acc: {acc:.4f}, '
                         f'MIoU: {mIou_best:.4f}, MF1: {mF1_best:.4f}, Kappa: {Kappa_best:.4f}')

    print('acc_best: ', acc_best)
    logging.info(f'acc_best: {acc_best:.4f}')
    # 最终结果
    print(f'\nTraining Finished. Best Model => Epoch {best_epoch}')
    print(f'Acc: {acc_best:.4f}, mIoU: {mIou_best:.4f}, MF1: {mF1_best:.4f}, '
          f'Kappa: {Kappa_best:.4f}')
    logging.info(f'Training Finished. Best Epoch: {best_epoch}')
    logging.info(f'Best Metrics => Acc: {acc_best:.4f}, mIoU: {mIou_best:.4f}, '
                 f'MF1: {mF1_best:.4f}, Kappa: {Kappa_best:.4f}')
#####   train   ####
time_start=time.time()
## epoch默认为50，此处便于训练设计小一点
train(net, optimizer, 50, scheduler)
time_end=time.time()
print('Total Time Cost: ', time_end-time_start)
logging.info(f'Total Time Cost: {time_end-time_start:.2f}')

#####   test   ####
# net.load_state_dict(torch.load('result/Vaihingen/segnet256_epoch26_91.89977754427548.pth'))
# net.eval()
# acc, all_preds, all_gts = test(net, test_ids, all=True, stride=32)
# for p, id_ in zip(all_preds, test_ids):
#     img = convert_to_color(p)
#     # plt.imshow(img) and plt.show()
#     io.imsave('./results/inference_tile{}.png'.format(id_), img)
