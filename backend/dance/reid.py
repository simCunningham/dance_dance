"""Person re-identification: turns a picture of a person into 512 numbers describing how they look
(clothes, hair, build), close together for the same person wherever they stand and whichever way
they face. The network is OSNet-AIN (Zhou et al., "Learning Generalisable Omni-Scale
Representations for Person Re-Identification"), with the authors' published weights."""
import cv2
import numpy as np
import torch
from torch import nn

REPO = "kaiyangzhou/osnet"
WEIGHTS = "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"


class Conv(nn.Module):
    def __init__(self, a, b, k=1, stride=1, norm=nn.BatchNorm2d, act=True):
        super().__init__()
        self.conv = nn.Conv2d(a, b, k, stride, k // 2, bias=False)
        if norm:
            self.bn = norm(b, affine=True)
        self.act = act

    def forward(self, x):
        x = self.conv(x)
        if hasattr(self, "bn"):
            x = self.bn(x)
        return x.relu() if self.act else x


class Light(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 1, bias=False)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return self.bn(self.conv2(self.conv1(x))).relu()


class Stream(nn.Module):
    def __init__(self, c, depth):
        super().__init__()
        self.layers = nn.Sequential(*[Light(c) for _ in range(depth)])

    def forward(self, x):
        return self.layers(x)


class Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // 16, 1)
        self.fc2 = nn.Conv2d(c // 16, c, 1)

    def forward(self, x):
        return x * self.fc2(self.fc1(x.mean((2, 3), keepdim=True)).relu()).sigmoid()


class Block(nn.Module):
    def __init__(self, a, b, instance):
        super().__init__()
        mid = b // 4
        self.conv1 = Conv(a, mid)
        self.conv2 = nn.ModuleList([Stream(mid, t) for t in range(1, 5)])
        self.gate = Gate(mid)
        self.conv3 = Conv(mid, b, norm=None if instance else nn.BatchNorm2d, act=False)
        self.downsample = Conv(a, b, act=False) if a != b else None
        if instance:
            self.IN = nn.InstanceNorm2d(b, affine=True)

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv3(sum(self.gate(stream(y)) for stream in self.conv2))
        if hasattr(self, "IN"):
            y = self.IN(y)
        return (y + (self.downsample(x) if self.downsample else x)).relu()


class OSNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = Conv(3, 64, 7, 2, norm=nn.InstanceNorm2d)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.conv2 = nn.Sequential(Block(64, 256, True), Block(256, 256, True))
        self.pool2 = nn.Sequential(Conv(256, 256), nn.AvgPool2d(2, 2))
        self.conv3 = nn.Sequential(Block(256, 384, False), Block(384, 384, True))
        self.pool3 = nn.Sequential(Conv(384, 384), nn.AvgPool2d(2, 2))
        self.conv4 = nn.Sequential(Block(384, 512, True), Block(512, 512, False))
        self.conv5 = Conv(512, 512)
        self.fc = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU())

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        return self.fc(self.conv5(self.conv4(x)).mean((2, 3)))


class Looks:
    def __init__(self, device):
        from huggingface_hub import hf_hub_download, try_to_load_from_cache

        path = try_to_load_from_cache(REPO, WEIGHTS) or hf_hub_download(REPO, WEIGHTS)
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.get("state_dict", state).items()}
        self.net = OSNet()
        self.net.load_state_dict({k: v for k, v in state.items() if not k.startswith("classifier")})  # strict
        self.net.eval().to(device)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, crops):
        """BGR crops of people -> one unit-length row per crop."""
        batch = np.stack([cv2.resize(c, (128, 256), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for c in crops])
        x = torch.from_numpy(batch.copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
        return nn.functional.normalize(self.net((x - self.mean) / self.std)).cpu().numpy()
