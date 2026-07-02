#============================================================================
# SplitfedV1(SFLV1) 학습 예제: CIFAR-10 데이터셋을 ResNet18 구조로 분할 학습

# 구현 버전 설명
# Version1: 소켓 통신 없이 단일 프로그램에서 시뮬레이션, DP/PixelDP 미사용
# Version2: 소켓 통신 사용, DP/PixelDP 미사용
# Version3: 소켓 통신 없이 단일 프로그램에서 시뮬레이션, DP/PixelDP 사용

# 이 파일은 Version1이며, 여러 클라이언트와 서버를 한 프로세스 안에서 흉내 낸다.
# ============================================================================
import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset
import torch.nn.functional as F
import math
from pandas import DataFrame

import random
import numpy as np
import copy
import argparse


SEED = 1234
# 실험 재현성을 높이기 위해 Python, NumPy, PyTorch 난수를 고정한다.
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    print(torch.cuda.get_device_name(0))    

#===================================================================
program = "SFLV1 ResNet18 on CIFAR10"
print(f"---------{program}----------")              # slurm/log 출력에서 어떤 실험인지 식별하기 위한 이름

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 학습/평가 로그를 색상으로 구분해서 출력하는 함수
def prRed(skk): print("\033[91m {}\033[00m" .format(skk)) 
def prGreen(skk): print("\033[92m {}\033[00m" .format(skk))     

#===================================================================
# 실행 시 조정 가능한 하이퍼파라미터와 데이터 경로 옵션
parser = argparse.ArgumentParser(description="SplitFedV1 ResNet18 on CIFAR-10")
parser.add_argument("--data-dir", default="data", help="CIFAR-10 download/cache directory")
parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if it is missing")
parser.add_argument("--num-users", type=int, default=5, help="Number of simulated clients")
parser.add_argument("--epochs", type=int, default=200, help="Number of global rounds")
parser.add_argument("--frac", type=float, default=1.0, help="Fraction of clients participating each round")
parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
parser.add_argument("--batch-size", type=int, default=256, help="Client train/test batch size")
parser.add_argument("--local-ep", type=int, default=1, help="Local epochs per client per round")
parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for quick train smoke runs")
parser.add_argument("--max-test-samples", type=int, default=None, help="Optional cap for quick test smoke runs")
args = parser.parse_args()

# 명령행 인자를 전역 설정값으로 반영한다.
num_users = args.num_users
epochs = args.epochs
frac = args.frac        # 각 라운드에 참여할 클라이언트 비율. 1이면 모든 클라이언트가 참여한다.
lr = args.lr
batch_size = args.batch_size
local_ep = args.local_ep
num_classes = 10


#=====================================================================================================
#                           클라이언트 측 모델 정의
#=====================================================================================================
# ResNet18의 앞부분을 클라이언트가 가진다.
# 클라이언트는 원본 이미지를 여기까지 forward 한 뒤 activation만 서버로 보낸다.
class ResNet18_client_side(nn.Module):
    def __init__(self):
        super(ResNet18_client_side, self).__init__()
        self.layer1 = nn.Sequential (
                nn.Conv2d(3, 64, kernel_size = 7, stride = 2, padding = 3, bias = False),
                nn.BatchNorm2d(64),
                nn.ReLU (inplace = True),
                nn.MaxPool2d(kernel_size = 3, stride = 2, padding =1),
            )
        self.layer2 = nn.Sequential  (
                nn.Conv2d(64, 64, kernel_size = 3, stride = 1, padding = 1, bias = False),
                nn.BatchNorm2d(64),
                nn.ReLU (inplace = True),
                nn.Conv2d(64, 64, kernel_size = 3, stride = 1, padding = 1),
                nn.BatchNorm2d(64),              
            )
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
        
        
    def forward(self, x):
        # 첫 residual block까지 계산하고, 이 activation이 서버 입력이 된다.
        resudial1 = F.relu(self.layer1(x))
        out1 = self.layer2(resudial1)
        out1 = out1 + resudial1 # 같은 feature map 크기라 downsampling 없이 residual connection을 더한다.
        resudial2 = F.relu(out1)
        return resudial2
 
 
           

net_glob_client = ResNet18_client_side()
if torch.cuda.device_count() > 1:
    print("We use",torch.cuda.device_count(), "GPUs")
    net_glob_client = nn.DataParallel(net_glob_client)    

net_glob_client.to(device)
print(net_glob_client)     

#=====================================================================================================
#                           서버 측 모델 정의
#=====================================================================================================
# 서버는 클라이언트 activation을 받아 ResNet18의 나머지 block과 classifier를 수행한다.
class Baseblock(nn.Module):
    expansion = 1
    def __init__(self, input_planes, planes, stride = 1, dim_change = None):
        super(Baseblock, self).__init__()
        self.conv1 = nn.Conv2d(input_planes, planes, stride =  stride, kernel_size = 3, padding = 1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, stride = 1, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dim_change = dim_change
        
    def forward(self, x):
        res = x
        output = F.relu(self.bn1(self.conv1(x)))
        output = self.bn2(self.conv2(output))
        
        if self.dim_change is not None:
            res =self.dim_change(res)
            
        output += res
        output = F.relu(output)
        
        return output


class ResNet18_server_side(nn.Module):
    def __init__(self, block, num_layers, classes):
        super(ResNet18_server_side, self).__init__()
        self.input_planes = 64
        self.layer3 = nn.Sequential (
                nn.Conv2d(64, 64, kernel_size = 3, stride = 1, padding = 1),
                nn.BatchNorm2d(64),
                nn.ReLU (inplace = True),
                nn.Conv2d(64, 64, kernel_size = 3, stride = 1, padding = 1),
                nn.BatchNorm2d(64),       
                )   
        
        self.layer4 = self._layer(block, 128, num_layers[0], stride = 2)
        self.layer5 = self._layer(block, 256, num_layers[1], stride = 2)
        self.layer6 = self._layer(block, 512, num_layers[2], stride = 2)
        # CIFAR-10은 입력이 32x32라 고정 7x7 pooling 대신 adaptive pooling을 사용한다.
        self.averagePool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, classes)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
        
        
    def _layer(self, block, planes, num_layers, stride = 2):
        dim_change = None
        # stride나 channel 수가 바뀌면 shortcut 경로도 같은 크기로 맞춰준다.
        if stride != 1 or planes != self.input_planes * block.expansion:
            dim_change = nn.Sequential(nn.Conv2d(self.input_planes, planes*block.expansion, kernel_size = 1, stride = stride),
                                       nn.BatchNorm2d(planes*block.expansion))
        netLayers = []
        netLayers.append(block(self.input_planes, planes, stride = stride, dim_change = dim_change))
        self.input_planes = planes * block.expansion
        for i in range(1, num_layers):
            netLayers.append(block(self.input_planes, planes))
            self.input_planes = planes * block.expansion
            
        return nn.Sequential(*netLayers)
        
    
    def forward(self, x):
        # 클라이언트에서 넘어온 activation을 이어 받아 서버 쪽 ResNet block을 계산한다.
        out2 = self.layer3(x)
        out2 = out2 + x          # 같은 크기의 residual connection
        x3 = F.relu(out2)
        
        x4 = self. layer4(x3)
        x5 = self.layer5(x4)
        x6 = self.layer6(x5)
        
        x7 = self.averagePool(x6)
        x8 = x7.view(x7.size(0), -1) 
        y_hat =self.fc(x8)
        
        return y_hat

net_glob_server = ResNet18_server_side(Baseblock, [2,2,2], num_classes)
if torch.cuda.device_count() > 1:
    print("We use",torch.cuda.device_count(), "GPUs")
    net_glob_server = nn.DataParallel(net_glob_server)   # 여러 GPU가 있으면 DataParallel로 감싼다.

net_glob_server.to(device)
print(net_glob_server)      

#===================================================================================
# 서버 측 학습/평가 loss와 accuracy를 라운드별로 저장할 리스트
loss_train_collect = []
acc_train_collect = []
loss_test_collect = []
acc_test_collect = []
batch_acc_train = []
batch_loss_train = []
batch_acc_test = []
batch_loss_test = []


criterion = nn.CrossEntropyLoss()
count1 = 0
count2 = 0
#====================================================================================================
#                                  서버 측 학습/평가 로직
#====================================================================================================
# 여러 클라이언트가 학습한 가중치를 단순 평균하는 FedAvg 함수
def FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], len(w))
    return w_avg


def calculate_accuracy(fx, y):
    # logits에서 가장 큰 class index를 예측값으로 사용한다.
    preds = fx.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    acc = 100.00 *correct.float()/preds.shape[0]
    return acc

# 라운드별 train/test 결과를 함께 출력하기 위해 전역 누적값을 사용한다.
acc_avg_all_user_train = 0
loss_avg_all_user_train = 0
loss_train_collect_user = []
acc_train_collect_user = []
loss_test_collect_user = []
acc_test_collect_user = []

w_glob_server = net_glob_server.state_dict()
w_locals_server = []

# 현재 서버 FedAvg에 반영된 클라이언트 id를 모은다.
idx_collect = []
l_epoch_check = False
fed_check = False
# 각 클라이언트별 서버 모델 사본을 준비한다.
# 단일 프로세스 시뮬레이션이라 list 안에 서버 모델 상태를 보관한다.
net_model_server = [net_glob_server for i in range(num_users)]
net_server = copy.deepcopy(net_model_server[0]).to(device)

# 서버 측 학습 함수
# 클라이언트가 보낸 activation(fx_client)을 받아 loss/backward를 수행하고,
# activation에 대한 gradient(dfx_client)를 다시 클라이언트로 돌려준다.
def train_server(fx_client, y, l_epoch_count, l_epoch, idx, len_batch):
    global net_model_server, criterion, optimizer_server, device, batch_acc_train, batch_loss_train, l_epoch_check, fed_check
    global loss_train_collect, acc_train_collect, count1, acc_avg_all_user_train, loss_avg_all_user_train, idx_collect, w_locals_server, w_glob_server, net_server
    global loss_train_collect_user, acc_train_collect_user, lr
    
    net_server = copy.deepcopy(net_model_server[idx]).to(device)
    net_server.train()
    optimizer_server = torch.optim.Adam(net_server.parameters(), lr = lr)

    
    # 서버 모델의 gradient를 초기화한다.
    optimizer_server.zero_grad()
    
    fx_client = fx_client.to(device)
    y = y.to(device)
    
    # 서버 모델 forward: 클라이언트 activation을 입력으로 사용한다.
    fx_server = net_server(fx_client)
    
    # 서버 출력과 정답 label로 loss/accuracy를 계산한다.
    loss = criterion(fx_server, y)
    acc = calculate_accuracy(fx_server, y)
    
    # 서버 backward를 통해 서버 weight gradient와 클라이언트 activation gradient를 계산한다.
    loss.backward()
    dfx_client = fx_client.grad.clone().detach()
    optimizer_server.step()
    
    batch_loss_train.append(loss.item())
    batch_acc_train.append(acc.item())
    
    # 현재 클라이언트에 대응하는 서버 모델 상태를 최신 상태로 갱신한다.
    net_model_server[idx] = copy.deepcopy(net_server)
    
    # count1은 한 클라이언트의 local epoch 안에서 batch 처리가 끝났는지 추적한다.
    count1 += 1
    if count1 == len_batch:
        acc_avg_train = sum(batch_acc_train)/len(batch_acc_train)
        loss_avg_train = sum(batch_loss_train)/len(batch_loss_train)
        
        batch_acc_train = []
        batch_loss_train = []
        count1 = 0
        
        prRed('Client{} Train => Local Epoch: {} \tAcc: {:.3f} \tLoss: {:.4f}'.format(idx, l_epoch_count, acc_avg_train, loss_avg_train))
        
        # 해당 클라이언트가 마지막 batch까지 학습한 서버 모델 weight를 저장한다.
        w_server = net_server.state_dict()      
        
        # local epoch이 끝나면 서버 FedAvg에 사용할 클라이언트별 서버 weight를 모은다.
        if l_epoch_count == l_epoch-1:
            
            l_epoch_check = True                # evaluate_server에서 local epoch 완료 여부를 확인할 flag
            w_locals_server.append(copy.deepcopy(w_server))
            
            # 현재 구현은 local epoch 전체 평균이 아니라 마지막으로 집계된 epoch 결과를 저장한다.
            # 마지막 학습 모델 기준 성능을 기록하려는 의도다.
            
            acc_avg_train_all = acc_avg_train
            loss_avg_train_all = loss_avg_train
                        
            # 클라이언트별 train 성능을 누적한다.
            loss_train_collect_user.append(loss_avg_train_all)
            acc_train_collect_user.append(acc_avg_train_all)
            
            # 이번 서버 FedAvg에 포함될 클라이언트 id를 기록한다.
            if idx not in idx_collect:
                idx_collect.append(idx) 
        
        # 모든 클라이언트의 서버 weight가 모이면 서버 측 FedAvg를 수행한다.
        if len(idx_collect) == num_users:
            fed_check = True                                                  # evaluate_server에서 federation 완료 로그를 찍기 위한 flag
                                   
            w_glob_server = FedAvg(w_locals_server)   
            
            # 평균낸 서버 global model을 모든 클라이언트용 서버 사본에 배포한다.
            net_glob_server.load_state_dict(w_glob_server)    
            net_model_server = [net_glob_server for i in range(num_users)]
            
            w_locals_server = []
            idx_collect = []
            
            acc_avg_all_user_train = sum(acc_train_collect_user)/len(acc_train_collect_user)
            loss_avg_all_user_train = sum(loss_train_collect_user)/len(loss_train_collect_user)
            
            loss_train_collect.append(loss_avg_all_user_train)
            acc_train_collect.append(acc_avg_all_user_train)
            
            acc_train_collect_user = []
            loss_train_collect_user = []
            
    # 클라이언트가 자기 앞쪽 모델을 backward 할 수 있도록 activation gradient를 반환한다.
    return dfx_client

# 서버 측 평가 함수
# 평가 때는 서버 weight를 업데이트하지 않고 loss/accuracy만 계산한다.
def evaluate_server(fx_client, y, idx, len_batch, ell):
    global net_model_server, criterion, batch_acc_test, batch_loss_test, check_fed, net_server, net_glob_server 
    global loss_test_collect, acc_test_collect, count2, num_users, acc_avg_train_all, loss_avg_train_all, w_glob_server, l_epoch_check, fed_check
    global loss_test_collect_user, acc_test_collect_user, acc_avg_all_user_train, loss_avg_all_user_train
    
    net = copy.deepcopy(net_model_server[idx]).to(device)
    net.eval()
  
    with torch.no_grad():
        fx_client = fx_client.to(device)
        y = y.to(device) 
        # 서버 모델 forward
        fx_server = net(fx_client)
        
        # 평가 loss/accuracy 계산
        loss = criterion(fx_server, y)
        acc = calculate_accuracy(fx_server, y)
        
        
        batch_loss_test.append(loss.item())
        batch_acc_test.append(acc.item())
        
               
        count2 += 1
        if count2 == len_batch:
            acc_avg_test = sum(batch_acc_test)/len(batch_acc_test)
            loss_avg_test = sum(batch_loss_test)/len(batch_loss_test)
            
            batch_acc_test = []
            batch_loss_test = []
            count2 = 0
            
            prGreen('Client{} Test =>                   \tAcc: {:.3f} \tLoss: {:.4f}'.format(idx, acc_avg_test, loss_avg_test))
            
            # 학습 쪽에서 local epoch 완료 flag가 켜졌으면 평가 성능도 클라이언트별로 저장한다.
            if l_epoch_check:
                l_epoch_check = False
                
                # 해당 클라이언트의 마지막 평가 loss/accuracy를 저장한다.
                acc_avg_test_all = acc_avg_test
                loss_avg_test_all = loss_avg_test
                        
                loss_test_collect_user.append(loss_avg_test_all)
                acc_test_collect_user.append(acc_avg_test_all)
                
            # 서버 FedAvg가 완료된 라운드라면 전체 클라이언트 평균 평가 결과를 출력한다.
            if fed_check:
                fed_check = False
                print("------------------------------------------------")
                print("------ Federation process at Server-Side ------- ")
                print("------------------------------------------------")
                
                acc_avg_all_user = sum(acc_test_collect_user)/len(acc_test_collect_user)
                loss_avg_all_user = sum(loss_test_collect_user)/len(loss_test_collect_user)
            
                loss_test_collect.append(loss_avg_all_user)
                acc_test_collect.append(acc_avg_all_user)
                acc_test_collect_user = []
                loss_test_collect_user= []
                              
                print("====================== SERVER V1==========================")
                print(' Train: Round {:3d}, Avg Accuracy {:.3f} | Avg Loss {:.3f}'.format(ell, acc_avg_all_user_train, loss_avg_all_user_train))
                print(' Test: Round {:3d}, Avg Accuracy {:.3f} | Avg Loss {:.3f}'.format(ell, acc_avg_all_user, loss_avg_all_user))
                print("==========================================================")
         
    return 

#==============================================================================================================
#                                       클라이언트 측 학습/평가 로직
#==============================================================================================================
# 전체 데이터셋에서 특정 클라이언트에 할당된 index만 보이도록 감싸는 Dataset 래퍼
class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label

# 클라이언트 하나의 학습/평가를 담당하는 객체
class Client(object):
    def __init__(self, net_client_model, idx, lr, device, dataset_train = None, dataset_test = None, idxs = None, idxs_test = None):
        self.idx = idx
        self.device = device
        self.lr = lr
        self.local_ep = local_ep
        # 각 클라이언트는 자신에게 배정된 train/test subset만 DataLoader로 읽는다.
        self.ldr_train = DataLoader(DatasetSplit(dataset_train, idxs), batch_size = batch_size, shuffle = True)
        self.ldr_test = DataLoader(DatasetSplit(dataset_test, idxs_test), batch_size = batch_size, shuffle = True)
        

    def train(self, net):
        # 클라이언트 측 모델 앞부분만 직접 학습한다.
        net.train()
        optimizer_client = torch.optim.Adam(net.parameters(), lr = self.lr) 
        
        for iter in range(self.local_ep):
            len_batch = len(self.ldr_train)
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer_client.zero_grad()
                # 클라이언트 모델 forward: 원본 이미지를 activation으로 변환한다.
                fx = net(images)
                # 서버 backward에서 activation gradient를 얻기 위해 leaf tensor로 분리한다.
                client_fx = fx.clone().detach().requires_grad_(True)
                
                # activation을 서버에 보내고, 서버에서 계산한 activation gradient를 받는다.
                dfx = train_server(client_fx, labels, iter, self.local_ep, self.idx, len_batch)
                
                # 서버에서 받은 gradient로 클라이언트 모델 앞부분을 backward/update 한다.
                fx.backward(dfx)
                optimizer_client.step()
                            
            
        return net.state_dict() 
    
    def evaluate(self, net, ell):
        # 평가 시에도 클라이언트는 activation만 만들고, 최종 loss/accuracy는 서버가 계산한다.
        net.eval()
           
        with torch.no_grad():
            len_batch = len(self.ldr_test)
            for batch_idx, (images, labels) in enumerate(self.ldr_test):
                images, labels = images.to(self.device), labels.to(self.device)
                # 클라이언트 모델 forward
                fx = net(images)
                
                # 평가용 activation을 서버로 전달한다.
                evaluate_server(fx, labels, self.idx, len_batch, ell)
            
        return          
#=====================================================================================================
# dataset_iid()는 데이터 index를 클라이언트 수만큼 랜덤하게 나눠 담은 dict를 만든다.
# 이 구현은 각 클라이언트가 비슷한 크기의 IID subset을 가진다고 가정한다.
def dataset_iid(dataset, num_users):
    
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace = False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users    
                          
#=============================================================================
#                         CIFAR-10 데이터 로딩 및 전처리
#============================================================================= 
# CIFAR-10 채널별 평균/표준편차로 normalize 한다.
mean = [0.4914, 0.4822, 0.4465]
std = [0.2470, 0.2435, 0.2616]

# train transform은 간단한 crop/flip augmentation을 포함한다.
train_transforms = transforms.Compose([
                        transforms.RandomCrop(32, padding=4),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize(mean = mean, std = std)
                        ])

# test transform은 평가 일관성을 위해 augmentation 없이 normalize만 수행한다.
test_transforms = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean = mean, std = std)
                        ])

# torchvision이 CIFAR-10을 내려받거나, 이미 내려받은 파일을 data-dir에서 읽는다.
dataset_train = datasets.CIFAR10(root=args.data_dir, train=True, download=args.download, transform=train_transforms)
dataset_test = datasets.CIFAR10(root=args.data_dir, train=False, download=args.download, transform=test_transforms)

# 빠른 실행 확인용으로 train/test 샘플 수를 제한할 수 있다.
if args.max_train_samples is not None:
    dataset_train = Subset(dataset_train, range(min(args.max_train_samples, len(dataset_train))))

if args.max_test_samples is not None:
    dataset_test = Subset(dataset_test, range(min(args.max_test_samples, len(dataset_test))))

if len(dataset_train) < num_users or len(dataset_test) < num_users:
    raise ValueError("num-users must be less than or equal to the train and test dataset sizes")

print(f"CIFAR-10 train samples: {len(dataset_train)}")
print(f"CIFAR-10 test samples: {len(dataset_test)}")

#----------------------------------------------------------------
# train/test dataset index를 클라이언트별로 나눈다.
dict_users = dataset_iid(dataset_train, num_users)
dict_users_test = dataset_iid(dataset_test, num_users)


#------------ 전체 SplitFed 학습/평가 루프 -----------------
net_glob_client.train()
# 클라이언트 측 global model weight를 보관한다.
w_glob_client = net_glob_client.state_dict()
# iter는 global round를 의미한다.
# 각 round마다 참여 클라이언트를 뽑고, 클라이언트 학습/서버 학습/평가/FedAvg를 수행한다.
for iter in range(epochs):
    m = max(int(frac * num_users), 1)
    idxs_users = np.random.choice(range(num_users), m, replace = False)
    w_locals_client = []
      
    for idx in idxs_users:
        local = Client(net_glob_client, idx, lr, device, dataset_train = dataset_train, dataset_test = dataset_test, idxs = dict_users[idx], idxs_test = dict_users_test[idx])
        # 클라이언트 측 학습. 내부에서 서버 측 학습도 함께 호출된다.
        w_client = local.train(net = copy.deepcopy(net_glob_client).to(device))
        w_locals_client.append(copy.deepcopy(w_client))
        
        # 현재 클라이언트 모델과 서버 모델로 평가한다.
        local.evaluate(net = copy.deepcopy(net_glob_client).to(device), ell= iter)
        
            
    # 참여한 클라이언트들의 client-side weight를 FedAvg로 평균낸다.
    print("-----------------------------------------------------------")
    print("------ FedServer: Federation process at Client-Side ------- ")
    print("-----------------------------------------------------------")
    w_glob_client = FedAvg(w_locals_client)   
    
    # 평균낸 client-side global model을 다음 round 시작점으로 사용한다.
    net_glob_client.load_state_dict(w_glob_client)    
    
#===================================================================================     

print("Training and Evaluation completed!")    

#===============================================================================
# 라운드별 train/test accuracy를 엑셀 파일로 저장한다.
# openpyxl 등이 없어서 엑셀 저장이 실패하면 CSV로 저장한다.
round_process = [i for i in range(1, len(acc_train_collect)+1)]
df = DataFrame({'round': round_process,'acc_train':acc_train_collect, 'acc_test':acc_test_collect})     
file_name = program+".xlsx"    
try:
    df.to_excel(file_name, sheet_name= "v1_test", index = False)
except ImportError:
    file_name = program+".csv"
    df.to_csv(file_name, index = False)

#=============================================================================
#                         프로그램 종료
#=============================================================================
