#============================================================================
# SplitfedV1(SFLV1) 학습 예제: CIFAR-10 데이터셋을 EViT-Tiny 구조로 분할 학습
# Optimizer variant: server-side optimizer를 매 batch마다 새로 만들지 않고
# client별 server-side 모델에 연결된 optimizer state를 유지한다.

# 구현 버전 설명
# Version1: 소켓 통신 없이 단일 프로그램에서 시뮬레이션, DP/PixelDP 미사용
# Version2: 소켓 통신 사용, DP/PixelDP 미사용
# Version3: 소켓 통신 없이 단일 프로그램에서 시뮬레이션, DP/PixelDP 사용

# 이 파일은 Version1이며, 여러 클라이언트와 서버를 한 프로세스 안에서 흉내 낸다.
# ============================================================================
import math

import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset
from pandas import DataFrame

import random
import numpy as np
import copy
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from deit_tiny_model import Block, DropPath, Mlp, PatchEmbed
except ModuleNotFoundError:
    from models.deit_tiny_model import Block, DropPath, Mlp, PatchEmbed

def set_seed(seed):
    # 실험 재현성을 높이기 위해 Python, NumPy, PyTorch/CUDA 난수를 함께 고정한다.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))    

#===================================================================
program = "SFLV1 EViT-Tiny Optimizer-Persistent on CIFAR10"
print(f"---------{program}----------")              # slurm/log 출력에서 어떤 실험인지 식별하기 위한 이름

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 학습/평가 로그를 색상으로 구분해서 출력하는 함수
def prRed(skk): print("\033[91m {}\033[00m" .format(skk)) 
def prGreen(skk): print("\033[92m {}\033[00m" .format(skk))     

#===================================================================
# 실행 시 조정 가능한 하이퍼파라미터와 데이터 경로 옵션
parser = argparse.ArgumentParser(description="SplitFedV1 EViT-Tiny with persistent server optimizers on CIFAR-10")
parser.add_argument("--data-dir", default="data", help="CIFAR-10 download/cache directory")
parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if it is missing")
parser.add_argument("--num-users", type=int, default=5, help="Number of simulated clients")
parser.add_argument("--epochs", type=int, default=200, help="Number of global rounds")
parser.add_argument("--frac", type=float, default=1.0, help="Fraction of clients participating each round")
parser.add_argument("--lr", type=float, default=0.0003, help="Learning rate")
parser.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay")
parser.add_argument("--batch-size", type=int, default=256, help="Client train/test batch size")
parser.add_argument("--local-ep", type=int, default=1, help="Local epochs per client per round")
parser.add_argument("--img-size", type=int, default=32, help="Input image size")
parser.add_argument("--patch-size", type=int, default=4, help="Patch size. Use 16 for official 224x224 DeiT/EViT-Tiny")
parser.add_argument("--embed-dim", type=int, default=192, help="EViT-Tiny embedding dimension")
parser.add_argument("--depth", type=int, default=12, help="Number of transformer blocks")
parser.add_argument("--num-heads", type=int, default=3, help="Number of attention heads")
parser.add_argument("--mlp-ratio", type=float, default=4.0, help="MLP expansion ratio")
parser.add_argument("--drop-rate", type=float, default=0.0, help="Dropout rate")
parser.add_argument("--attn-drop-rate", type=float, default=0.0, help="Attention dropout rate")
parser.add_argument("--drop-path-rate", type=float, default=0.1, help="Maximum stochastic depth rate")
parser.add_argument("--client-layers", type=int, default=3, help="Number of transformer blocks placed on the client side")
parser.add_argument("--keep-rate", type=float, default=0.7, help="Patch token keep ratio at the split point")
parser.add_argument("--fuse-token", action="store_true", help="Fuse discarded split-point tokens into one extra token")
parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for quick train smoke runs")
parser.add_argument("--max-test-samples", type=int, default=None, help="Optional cap for quick test smoke runs")
parser.add_argument("--results-dir", default="results_SFLV1_EViT_Optimizer", help="Directory for args, metrics, and communication logs")
parser.add_argument("--run-name", default=None, help="Optional run folder name under results-dir")
parser.add_argument("--seed", type=int, default=1234, help="Random seed for reproducible experiments")
args = parser.parse_args()

set_seed(args.seed)
print(f"Random seed: {args.seed}")

run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = Path(args.results_dir)
run_dir = results_dir / run_name
run_dir.mkdir(parents=True, exist_ok=True)

args_to_save = vars(args).copy()
args_to_save["server_optimizer_persistent"] = True
args_to_save["server_optimizer_state_after_fedavg"] = "preserved"
with (run_dir / "args.json").open("w", encoding="utf-8") as f:
    json.dump(args_to_save, f, indent=2, sort_keys=True)

print(f"Results directory: {run_dir}")

# 명령행 인자를 전역 설정값으로 반영한다.
num_users = args.num_users
epochs = args.epochs
frac = args.frac        # 각 라운드에 참여할 클라이언트 비율. 1이면 모든 클라이언트가 참여한다.
lr = args.lr
weight_decay = args.weight_decay
batch_size = args.batch_size
local_ep = args.local_ep
num_classes = 10
img_size = args.img_size
patch_size = args.patch_size
embed_dim = args.embed_dim
depth = args.depth
num_heads = args.num_heads
mlp_ratio = args.mlp_ratio
drop_rate = args.drop_rate
attn_drop_rate = args.attn_drop_rate
drop_path_rate = args.drop_path_rate
client_layers = args.client_layers
keep_rate = args.keep_rate
fuse_token = args.fuse_token
selected_num_users = num_users

if not 1 <= client_layers <= depth:
    raise ValueError("--client-layers must be between 1 and --depth for split-point EViT reduction")
if img_size % patch_size != 0:
    raise ValueError("--img-size must be divisible by --patch-size")
if not 0 < keep_rate <= 1:
    raise ValueError("--keep-rate must be in (0, 1]")

num_patch_tokens = (img_size // patch_size) ** 2
kept_patch_tokens = math.ceil(keep_rate * num_patch_tokens)
split_reduces_tokens = kept_patch_tokens < num_patch_tokens
split_output_tokens = 1 + kept_patch_tokens + int(fuse_token and split_reduces_tokens) #fuse token이 있다면 1 추가
print(
    "Split-point token reduction: "
    f"patch tokens {num_patch_tokens} -> {kept_patch_tokens}, "
    f"total tokens {num_patch_tokens + 1} -> {split_output_tokens}, "
    f"fuse_token={fuse_token}"
)


#=====================================================================================================
#                           EViT split-point token reduction 모듈
#=====================================================================================================
# EViT 원 코드와 동일한 아이디어로 CLS token이 각 patch token에 주는 attention을 기준으로
# split point에서 한 번만 top-k patch token을 남긴다. fuse_token=True이면 버려질 token들을
# CLS attention 가중합으로 하나의 extra token에 합쳐 정보 손실을 줄인다.
def complement_idx(idx, dim):
    # idx의 마지막 차원에 들어 있는 index를 제외한 나머지 index를 batch별로 계산한다.
    base = torch.arange(dim, device=idx.device)
    ndim = idx.ndim
    dims = idx.shape[:-1] + (-1,)
    for _ in range(1, ndim):
        base = base.unsqueeze(0)
    base = base.expand(*dims)
    masked = torch.scatter(base, -1, idx, 0)
    compl, _ = torch.sort(masked, dim=-1, descending=False)
    compl = compl.permute(-1, *tuple(range(ndim - 1)))
    compl = compl[idx.shape[-1]:].permute(*(tuple(range(1, ndim)) + (0,)))
    return compl


class SplitPointAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, split_keep_rate):
        batch_size, num_tokens, channels = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(
            batch_size,
            num_tokens,
            3,
            self.num_heads,
            channels // self.num_heads,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # attention 수행 
        x = (attn @ v).transpose(1, 2).reshape(batch_size, num_tokens, channels)
        x = self.proj(x)
        x = self.proj_drop(x)

        num_patch_tokens = num_tokens - 1 # cls 토큰 제외 
        left_tokens = math.ceil(split_keep_rate * num_patch_tokens)
        left_tokens = min(max(left_tokens, 1), num_patch_tokens)
        if left_tokens >= num_patch_tokens:
            return x, None, None, None

        # top_k token 뽑음
        cls_attn = attn[:, :, 0, 1:].mean(dim=1) # attention head 방향으로 평균
        _, idx = torch.topk(cls_attn, left_tokens, dim=1, largest=True, sorted=True) #cls_attn 값이 큰 index를 left_tokens 개수만큼 추출
        gather_index = idx.unsqueeze(-1).expand(-1, -1, channels) 
        return x, gather_index, idx, cls_attn


class EViTSplitBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        split_keep_rate=0.7,
        fuse_token=False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SplitPointAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )
        self.split_keep_rate = split_keep_rate
        self.fuse_token = fuse_token

    def forward(self, x):
        batch_size, num_tokens, channels = x.shape
        # attention 수행 
        attn_out, gather_index, idx, cls_attn = self.attn(self.norm1(x), self.split_keep_rate)
        x = x + self.drop_path(attn_out)

        if gather_index is not None:
            non_cls = x[:, 1:]
            kept_tokens = torch.gather(non_cls, dim=1, index=gather_index)

            if self.fuse_token:
                compl = complement_idx(idx, num_tokens - 1)
                dropped_tokens = torch.gather(
                    non_cls,
                    dim=1,
                    index=compl.unsqueeze(-1).expand(batch_size, -1, channels),
                )
                dropped_attn = torch.gather(cls_attn, dim=1, index=compl)
                extra_token = torch.sum(
                    dropped_tokens * dropped_attn.unsqueeze(-1),
                    dim=1,
                    keepdim=True,
                )
                x = torch.cat([x[:, :1], kept_tokens, extra_token], dim=1)
            else:
                x = torch.cat([x[:, :1], kept_tokens], dim=1)

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


#=====================================================================================================
#                           클라이언트 측 EViT-Tiny 모델 정의
#=====================================================================================================
# 클라이언트는 patch embedding, cls/pos embedding, 앞쪽 transformer block을 가진다.
# 마지막 client block에서만 EViT 방식으로 token을 줄여 split activation 전송량을 낮춘다.
# forward 결과는 [batch, token_count, embed_dim] 형태의 activation이며 서버 입력이 된다.
class EViTTiny_client_side(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList()
        for i in range(client_layers):
            if i == client_layers - 1:
                self.blocks.append(
                    EViTSplitBlock(
                        dim=embed_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=True,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[i],
                        split_keep_rate=keep_rate,
                        fuse_token=fuse_token,
                    )
                )
            else:
                self.blocks.append(
                    Block(
                        dim=embed_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=True,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[i],
                    )
                )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, x):
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for block in self.blocks:
            x = block(x)
        return x


net_glob_client = EViTTiny_client_side()
if torch.cuda.device_count() > 1:
    print("We use",torch.cuda.device_count(), "GPUs")
    net_glob_client = nn.DataParallel(net_glob_client)

net_glob_client.to(device)
print(net_glob_client)

#=====================================================================================================
#                           서버 측 EViT-Tiny 모델 정의
#=====================================================================================================
# 서버는 나머지 transformer block, final norm, classification head를 가진다.
class EViTTiny_server_side(nn.Module):
    def __init__(self):
        super().__init__()
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
            )
            for i in range(client_layers, depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        cls_token = x[:, 0]
        return self.head(cls_token)


net_glob_server = EViTTiny_server_side()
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


def tensor_payload_bytes(tensor):
    # 실제 네트워크 프로토콜 오버헤드나 압축은 제외하고 tensor 자체 byte 수만 계산한다.
    return int(tensor.numel() * tensor.element_size())


def activation_token_count(tensor):
    # activation/gradient tensor는 [batch, token_count, embed_dim] 형태다.
    if tensor.ndim < 3:
        return 0
    return int(tensor.shape[0] * tensor.shape[1])


def empty_comm_record(round_id, client_id):
    return {
        'round': round_id,
        'client': client_id,
        'train_c2s_activation_bytes': 0,
        'train_c2s_activation_tokens': 0,
        'train_c2s_label_bytes': 0,
        'train_s2c_gradient_bytes': 0,
        'train_s2c_gradient_tokens': 0,
        'eval_c2s_activation_bytes': 0,
        'eval_c2s_activation_tokens': 0,
        'eval_c2s_label_bytes': 0,
        'eval_s2c_bytes': 0,
    }


def get_comm_record(round_id, client_id):
    key = (round_id, client_id)
    if key not in communication_collect:
        communication_collect[key] = empty_comm_record(round_id, client_id)
    return communication_collect[key]


def add_comm_bytes(round_id, client_id, field, num_bytes):
    record = get_comm_record(round_id, client_id)
    record[field] += int(num_bytes)


def add_comm_count(round_id, client_id, field, value):
    record = get_comm_record(round_id, client_id)
    record[field] += int(value)

# 라운드별 train/test 결과를 함께 출력하기 위해 전역 누적값을 사용한다.
acc_avg_all_user_train = 0
loss_avg_all_user_train = 0
loss_train_collect_user = []
acc_train_collect_user = []
loss_test_collect_user = []
acc_test_collect_user = []
communication_collect = {}
current_round = 0

w_glob_server = net_glob_server.state_dict()
w_locals_server = []

# 현재 서버 FedAvg에 반영된 클라이언트 id를 모은다.
idx_collect = []
l_epoch_check = False
fed_check = False
def make_server_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


# 각 클라이언트별 server-side 모델과 optimizer를 함께 준비한다.
# 기존 구현은 train_server()가 호출될 때마다 서버 optimizer를 새로 만들었기 때문에
# AdamW의 momentum/variance state가 매 batch마다 초기화됐다. 이 variant는 client별
# server-side 모델에 연결된 optimizer를 유지해서, split 이후 파트도 FL client의
# local optimizer처럼 이어서 업데이트되도록 한다.
net_model_server = [copy.deepcopy(net_glob_server).to(device) for _ in range(num_users)]
optimizer_model_server = [make_server_optimizer(model) for model in net_model_server]
net_server = net_model_server[0]

# 서버 측 학습 함수
# 클라이언트가 보낸 activation(fx_client)을 받아 loss/backward를 수행하고,
# activation에 대한 gradient(dfx_client)를 다시 클라이언트로 돌려준다.
def train_server(fx_client, y, l_epoch_count, l_epoch, idx, len_batch):
    global net_model_server, optimizer_model_server, criterion, optimizer_server, device, batch_acc_train, batch_loss_train, l_epoch_check, fed_check
    global loss_train_collect, acc_train_collect, count1, acc_avg_all_user_train, loss_avg_all_user_train, idx_collect, w_locals_server, w_glob_server, net_server
    global loss_train_collect_user, acc_train_collect_user, lr, weight_decay, selected_num_users, current_round
    
    net_server = net_model_server[idx]
    net_server.train()
    optimizer_server = optimizer_model_server[idx]

    
    # 서버 모델의 gradient를 초기화한다.
    optimizer_server.zero_grad()
    
    fx_client = fx_client.to(device)
    y = y.to(device)
    add_comm_bytes(current_round, idx, 'train_c2s_activation_bytes', tensor_payload_bytes(fx_client))
    add_comm_count(current_round, idx, 'train_c2s_activation_tokens', activation_token_count(fx_client))
    add_comm_bytes(current_round, idx, 'train_c2s_label_bytes', tensor_payload_bytes(y))
    
    # 서버 모델 forward: 클라이언트 activation을 입력으로 사용한다.
    fx_server = net_server(fx_client)
    
    # 서버 출력과 정답 label로 loss/accuracy를 계산한다.
    loss = criterion(fx_server, y)
    acc = calculate_accuracy(fx_server, y)
    
    # 서버 backward를 통해 서버 weight gradient와 클라이언트 activation gradient를 계산한다.
    loss.backward()
    dfx_client = fx_client.grad.clone().detach()
    add_comm_bytes(current_round, idx, 'train_s2c_gradient_bytes', tensor_payload_bytes(dfx_client))
    add_comm_count(current_round, idx, 'train_s2c_gradient_tokens', activation_token_count(dfx_client))
    optimizer_server.step()
    
    batch_loss_train.append(loss.item())
    batch_acc_train.append(acc.item())
    
    # net_server는 net_model_server[idx]와 같은 객체라 optimizer.step() 결과가 그대로 유지된다.
    net_model_server[idx] = net_server
    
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
        
        # 이번 라운드에 선택된 클라이언트의 서버 weight가 모두 모이면 서버 측 FedAvg를 수행한다.
        if len(idx_collect) == selected_num_users:
            fed_check = True                                                  # evaluate_server에서 federation 완료 로그를 찍기 위한 flag
                                   
            w_glob_server = FedAvg(w_locals_server)   
            
            # 평균낸 서버 global model을 모든 클라이언트용 서버 사본에 배포한다.
            # optimizer_model_server는 재생성하지 않는다. 각 client의 AdamW state를 유지한 채
            # 파라미터만 FedAvg 결과로 동기화해서 connected FL에 가까운 흐름을 만든다.
            net_glob_server.load_state_dict(w_glob_server)    
            for server_idx in range(num_users):
                net_model_server[server_idx].load_state_dict(w_glob_server)
            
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
    global loss_test_collect_user, acc_test_collect_user, acc_avg_all_user_train, loss_avg_all_user_train, current_round
    
    net = copy.deepcopy(net_model_server[idx]).to(device)
    net.eval()
  
    with torch.no_grad():
        fx_client = fx_client.to(device)
        y = y.to(device) 
        add_comm_bytes(current_round, idx, 'eval_c2s_activation_bytes', tensor_payload_bytes(fx_client))
        add_comm_count(current_round, idx, 'eval_c2s_activation_tokens', activation_token_count(fx_client))
        add_comm_bytes(current_round, idx, 'eval_c2s_label_bytes', tensor_payload_bytes(y))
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
        optimizer_client = torch.optim.AdamW(net.parameters(), lr = self.lr, weight_decay = weight_decay) 
        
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
if img_size == 32:
    train_transforms = transforms.Compose([
                            transforms.RandomCrop(32, padding=4),
                            transforms.RandomHorizontalFlip(),
                            transforms.ToTensor(),
                            transforms.Normalize(mean = mean, std = std)
                            ])
else:
    train_transforms = transforms.Compose([
                            transforms.Resize(img_size),
                            transforms.RandomCrop(img_size, padding=max(img_size // 8, 1)),
                            transforms.RandomHorizontalFlip(),
                            transforms.ToTensor(),
                            transforms.Normalize(mean = mean, std = std)
                            ])

# test transform은 평가 일관성을 위해 augmentation 없이 normalize만 수행한다.
test_transforms = transforms.Compose([
                        transforms.Resize(img_size),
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
    current_round = iter + 1
    m = max(int(frac * num_users), 1)
    idxs_users = np.random.choice(range(num_users), m, replace = False)
    selected_num_users = len(idxs_users)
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
# 라운드별 train/test accuracy를 결과 폴더에 저장한다.
round_process = [i for i in range(1, len(acc_train_collect)+1)]
df = DataFrame({'round': round_process,'acc_train':acc_train_collect, 'acc_test':acc_test_collect})     
metrics_csv_name = run_dir / "metrics.csv"
metrics_xlsx_name = run_dir / "metrics.xlsx"
df.to_csv(metrics_csv_name, index = False)
try:
    df.to_excel(metrics_xlsx_name, sheet_name= "v1_test", index = False)
except ImportError:
    pass

communication_rows = []
for key in sorted(communication_collect.keys()):
    record = copy.deepcopy(communication_collect[key])
    record['train_c2s_total_bytes'] = (
        record['train_c2s_activation_bytes'] + record['train_c2s_label_bytes']
    )
    record['train_s2c_total_bytes'] = record['train_s2c_gradient_bytes']
    record['eval_c2s_total_bytes'] = (
        record['eval_c2s_activation_bytes'] + record['eval_c2s_label_bytes']
    )
    record['eval_s2c_total_bytes'] = record['eval_s2c_bytes']
    record['total_c2s_bytes'] = (
        record['train_c2s_total_bytes'] + record['eval_c2s_total_bytes']
    )
    record['total_s2c_bytes'] = (
        record['train_s2c_total_bytes'] + record['eval_s2c_total_bytes']
    )
    record['total_bytes'] = record['total_c2s_bytes'] + record['total_s2c_bytes']
    record['total_mib'] = record['total_bytes'] / (1024 ** 2)
    communication_rows.append(record)

communication_file_name = run_dir / "communication.csv"
df_communication = DataFrame(communication_rows)
df_communication.to_csv(communication_file_name, index = False)

print(f"Saved metrics to: {metrics_csv_name}")
print(f"Saved communication metrics to: {communication_file_name}")

#=============================================================================
#                         프로그램 종료
#=============================================================================
