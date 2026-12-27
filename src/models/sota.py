"""Prompt-free P5 comparators. All return one BCHW logit map for the shared loss.

Architectures: Fan et al. PraNet (ResNet-50 substitution), Dong et al. Polyp-PVT,
and U-Net with a ResNet-34 encoder. See README for the protocol adaptations.
"""
import torch
from torch import nn
from torch.nn import functional as F

from src.p5 import check_weights


def resize(x, ref, *, corners=False):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=corners)


def conv_bn(inputs, outputs, kernel=3, dilation=1):
    padding = tuple(k // 2 for k in kernel) if isinstance(kernel, tuple) else kernel // 2 * dilation
    return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, padding=padding, dilation=dilation,
                                   bias=False), nn.BatchNorm2d(outputs))


def backbone(mode, checkpoint):
    """Strictly load a complete classifier, then retain just its feature extractor."""
    from torchvision.models import resnet34, resnet50

    if mode == "polyp_pvt_b2":
        import timm
        net = timm.create_model("pvt_v2_b2.in1k", pretrained=False)
    else:
        net = {"pranet_r50": resnet50, "unet_r34": resnet34}[mode](weights=None)
    if checkpoint is not None:
        check_weights(mode, checkpoint)
        net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    if mode == "polyp_pvt_b2":
        return nn.ModuleList([nn.Sequential(net.patch_embed, net.stages[0]), *list(net.stages)[1:]])
    return nn.ModuleList([nn.Sequential(net.conv1, net.bn1, net.relu),
                          nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3, net.layer4])


class UNet(nn.Module):
    """Five decoder scales, with the four highest-resolution ResNet skips."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        for inputs, outputs in ((512+256, 256), (256+128, 128), (128+64, 64), (64+64, 32), (32, 16)):
            self.blocks.append(nn.Sequential(conv_bn(inputs, outputs), nn.ReLU(),
                                             conv_bn(outputs, outputs), nn.ReLU()))
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, features, images):
        x = features[-1]
        for i, skip in enumerate(reversed(features[:-1])):
            x = self.blocks[i](torch.cat((resize(x, skip), skip), dim=1))
        return self.out(self.blocks[-1](resize(x, images)))


class PyramidFusion(nn.Module):
    """Three-way multiplicative aggregation used by both PraNet and Polyp-PVT."""

    def __init__(self, out_channels):
        super().__init__()
        self.coarse_mid = conv_bn(32, 32)
        self.coarse_fine = conv_bn(32, 32)
        self.mid_fine = conv_bn(32, 32)
        self.skip_mid = conv_bn(32, 32)
        self.skip_fine = conv_bn(64, 64)
        self.merge = conv_bn(64, 64)
        self.out = nn.Sequential(conv_bn(96, 96), conv_bn(96, out_channels))

    def forward(self, fine, mid, coarse):
        up = resize(coarse, mid, corners=True)
        mid_product = mid * self.coarse_mid(up)
        fine_product = (fine * self.coarse_fine(resize(up, fine, corners=True))
                        * self.mid_fine(resize(mid, fine, corners=True)))
        merged = self.merge(torch.cat((mid_product, self.skip_mid(up)), 1))
        return self.out(torch.cat((fine_product, self.skip_fine(resize(merged, fine, corners=True))), 1))


class ReceptiveField(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.paths = nn.ModuleList([conv_bn(width, 32, 1)])
        for k in (3, 5, 7):
            self.paths.append(nn.Sequential(conv_bn(width, 32, 1), conv_bn(32, 32, (1, k)),
                                            conv_bn(32, 32, (k, 1)), conv_bn(32, 32, 3, dilation=k)))
        self.reduce = conv_bn(128, 32)
        self.shortcut = conv_bn(width, 32, 1)

    def forward(self, x):
        return F.relu(self.reduce(torch.cat([path(x) for path in self.paths], 1)) + self.shortcut(x))


def refinement(width, hidden, kernel, count, last):
    layers = [conv_bn(width, hidden, 1)]
    for _ in range(count):
        layers.extend((conv_bn(hidden, hidden, kernel), nn.ReLU()))
    return nn.Sequential(*layers, conv_bn(hidden, 1, last))


class PraNet(nn.Module):
    """Partial decoder and three reverse-attention refinements, final prediction only."""

    def __init__(self):
        super().__init__()
        self.rfb = nn.ModuleList(ReceptiveField(c) for c in (512, 1024, 2048))
        self.aggregate = PyramidFusion(96)
        self.coarse = nn.Conv2d(96, 1, 1)
        self.reverse = nn.ModuleList([refinement(2048, 256, 5, 3, 1),
                                      refinement(1024, 64, 3, 2, 3),
                                      refinement(512, 64, 3, 2, 3)])

    def forward(self, features, images):
        scales = features[-3:]
        pyramid = [block(x) for block, x in zip(self.rfb, scales, strict=True)]
        mask = self.coarse(self.aggregate(*pyramid))
        for block, x in zip(self.reverse, reversed(scales), strict=True):
            prior = resize(mask, x)
            mask = prior + block(x * (1 - prior.sigmoid()))
        return resize(mask.float(), images)


class GraphRefinement(nn.Module):
    """Polyp-PVT similarity aggregation with 4x4 anchors and 16 state channels."""

    def __init__(self):
        super().__init__()
        self.state = nn.Conv2d(32, 16, 1)
        self.project = nn.Conv2d(32, 16, 1)
        self.node_mix = nn.Conv1d(16, 16, 1)
        self.state_mix = nn.Conv1d(16, 16, 1, bias=False)
        self.expand = nn.Conv2d(16, 32, 1, bias=False)

    def forward(self, x, edge):
        # Sum over spatial locations in FP32 to avoid FP16 overflow in graph products.
        proj, state = self.project(x), self.state(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            weight = edge.float().softmax(dim=1)[:, 1:2]
            anchors = F.adaptive_avg_pool2d(proj.float() * weight, 6)[:, :, 1:-1, 1:-1]
            affinities = anchors.flatten(2).transpose(1, 2) @ proj.float().flatten(2)
            assign = affinities.softmax(dim=1)
            nodes = state.float().flatten(2) @ assign.transpose(1, 2)
        mixed = self.node_mix(nodes.transpose(1, 2)).transpose(1, 2) - nodes
        updated = F.relu(self.state_mix(mixed))
        pixels = (updated @ assign).reshape_as(state)
        return x + self.expand(pixels)


class PolypPVT(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Sequential(nn.Conv2d(64, 4, 1, bias=False), nn.ReLU(),
                                     nn.Conv2d(4, 64, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.edge = conv_bn(64, 32, 1)
        self.translate = nn.ModuleList(conv_bn(c, 32, 1) for c in (128, 320, 512))
        self.fusion = PyramidFusion(32)
        self.graph = GraphRefinement()
        self.out_fusion = nn.Conv2d(32, 1, 1)
        self.out_graph = nn.Conv2d(32, 1, 1)

    def forward(self, features, images):
        stem, *stages = features
        ch = self.channel(F.adaptive_avg_pool2d(stem, 1)) + self.channel(F.adaptive_max_pool2d(stem, 1))
        x = stem * ch.sigmoid()
        locations = torch.cat((x.mean(1, keepdim=True), x.max(1, keepdim=True).values), 1)
        edge = self.edge(x * self.spatial(locations).sigmoid())
        fused = self.fusion(*(m(t) for m, t in zip(self.translate, stages, strict=True)))
        refined = self.graph(fused, resize(edge, fused, corners=True))
        return resize(self.out_fusion(fused).float() + self.out_graph(refined).float(), images)


class AutomaticSegmenter(nn.Module):
    """One full fine-tune, using exactly the same normalized input as the SAM models."""

    def __init__(self, mode, checkpoint=None):
        super().__init__()
        self.mode = mode
        self.lora_targets = []
        self.encoder = backbone(mode, checkpoint)
        self.decoder = {"pranet_r50": PraNet, "polyp_pvt_b2": PolypPVT, "unet_r34": UNet}[mode]()

    def forward(self, images):
        x, features = images, []
        for block in self.encoder:
            x = block(x)
            features.append(x)
        return self.decoder(features, images).float()
