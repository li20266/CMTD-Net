import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Recurrent_block3D(nn.Module):
    def __init__(self, ch_out, t=2):
        super(Recurrent_block3D, self).__init__()
        self.t = t
        self.ch_out = ch_out
        self.conv = nn.Conv3d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True)
        self.IN = nn.InstanceNorm3d(ch_out)
        self.ReLU = nn.ReLU(inplace=True)

    def forward(self, x):
        for i in range(self.t):
            if i == 0:
                x1 = self.conv(x)
                x1 = self.IN(x1)
                x1 = self.ReLU(x1)
            x1 = self.conv(x + x1)
            x1 = self.IN(x1)
            x1 = self.ReLU(x1)
        return x1


class RRCNN_block3D(nn.Module):
    def __init__(self, ch, t=2):
        super(RRCNN_block3D, self).__init__()
        self.RCNN = Recurrent_block3D(ch, t=t)
        self.Conv_1x1 = nn.Conv3d(ch, ch, kernel_size=3, stride=1, padding=1)
        self.IN = nn.InstanceNorm3d(ch)
        self.ReLU = nn.ReLU(inplace=True)

    def forward(self, x):
        x0 = self.Conv_1x1(x)
        x0 = self.IN(x0)
        x0 = self.ReLU(x0)
        x1 = self.RCNN(x0)
        return x + x1


class DenseDownsample3D(nn.Module):
    def __init__(self, ch):
        super(DenseDownsample3D, self).__init__()
        self.conv = nn.Conv3d(ch, ch, kernel_size=3, stride=2, padding=1, bias=True)
        self.IN = nn.InstanceNorm3d(ch)
        self.ReLU = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(2, 2)

    def forward(self, x):
        return torch.cat([self.ReLU(self.IN(self.conv(x))), self.pool(x)], dim=1)


class DenseEncoder3D(nn.Module):
    def __init__(self, in_channels=1, init_channels=64):
        super(DenseEncoder3D, self).__init__()
        self.init_conv = nn.Sequential(
            nn.Conv3d(in_channels, init_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm3d(init_channels),
            nn.ReLU(inplace=True)
        )
        self.block1 = RRCNN_block3D(init_channels)
        self.down1 = DenseDownsample3D(init_channels)
        self.block2 = RRCNN_block3D(init_channels * 2)
        self.down2 = DenseDownsample3D(init_channels * 2)
        self.block3 = RRCNN_block3D(init_channels * 4)
        self.down3 = DenseDownsample3D(init_channels * 4)
        self.block4 = RRCNN_block3D(init_channels * 8)

    def forward(self, x):
        f0 = self.init_conv(x)          # (B, 64, D, H, W)
        f1 = self.block1(f0)            # (B, 64, D, H, W)
        d1 = self.down1(f1)             # (B, 128, D/2, H/2, W/2)
        f2 = self.block2(d1)            # (B, 128, D/2, H/2, W/2)
        d2 = self.down2(f2)             # (B, 256, D/4, H/4, W/4)
        f3 = self.block3(d2)            # (B, 256, D/4, H/4, W/4)
        d3 = self.down3(f3)             # (B, 512, D/8, H/8, W/8)
        f4 = self.block4(d3)            # (B, 512, D/8, H/8, W/8)
        return [f1, f2, f3, f4]


class ECAAttention(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super(ECAAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        k_size = int(abs((math.log2(channels) / gamma) + (b / gamma)))
        k_size = max(k_size if k_size % 2 else k_size + 1, 3)  # Make it odd and at least 3
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.dim() == 4:
            y = self.avg_pool(x)
            y = y.squeeze(-1).squeeze(-1)
        elif x.dim() == 3:
            y = torch.mean(x, dim=2)
        else:
            y = x

        y = y.unsqueeze(1)
        y = self.conv(y)
        y = y.squeeze(1)
        y = self.sigmoid(y)

        if x.dim() == 4:
            return x * y.unsqueeze(-1).unsqueeze(-1)
        elif x.dim() == 3:
            return x * y.unsqueeze(-1)
        else:
            return x * y


class MultiScaleClassifier(nn.Module):
    def __init__(self, channels=[64,128,256,512], num_classes=2, hidden_dim=256):
        super().__init__()
        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
                nn.Linear(ch, hidden_dim),
                nn.ReLU()
            ) for ch in channels
        ])
        self.logits1_layers = nn.ModuleList([nn.Linear(hidden_dim, num_classes) for _ in channels])
        self.logits2_layers = nn.ModuleList([nn.Linear(hidden_dim, num_classes) for _ in channels])
        self.fusion_logits = nn.Parameter(torch.zeros(len(channels)))
        self.weight_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.ReLU()
        )
        self.fusion_logits1 = nn.Parameter(torch.zeros(len(channels)))
        self.weight_predictor1 = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.ReLU()
        )

    def forward(self, features):
        proj_feats = []
        logits1_list = []
        logits2_list = []
        for proj, logit1_layer, logit2_layer, feat in zip(self.projectors, self.logits1_layers, self.logits2_layers, features):
            h = proj(feat)
            logits1 = logit1_layer(h)
            logits2 = logit2_layer(h)
            proj_feats.append(h)
            logits1_list.append(logits1)
            logits2_list.append(logits2)
        stacked = torch.stack(proj_feats, dim=1)  # (B, n_scales, hidden)
        weights = self.weight_predictor(stacked).squeeze(-1)
        weights = torch.softmax(weights + self.fusion_logits.view(1, -1), dim=1)
        weights1 = self.weight_predictor1(stacked).squeeze(-1)
        weights1 = torch.softmax(weights1 + self.fusion_logits1.view(1, -1), dim=1)
        fused_logits = torch.sum(torch.stack(logits1_list, dim=1) * weights.unsqueeze(-1), dim=1)
        fused_logits1 = torch.sum(torch.stack(logits2_list, dim=1) * weights1.unsqueeze(-1), dim=1)
        cls_feature = torch.sum(stacked * weights.unsqueeze(-1), dim=1)
        cls_feature1 = torch.sum(stacked * weights1.unsqueeze(-1), dim=1)
        return fused_logits, fused_logits1, cls_feature, cls_feature1


class GatedSkipDecoder(nn.Module):
    def __init__(self, encoder_channels=[64,128,256,512], out_channels=1, lightweight=False):
        super().__init__()
        self.lightweight = lightweight
        self.up4 = nn.ConvTranspose3d(
            in_channels=512,
            out_channels=256,
            kernel_size=2,
            stride=2
        )
        self.conv4 = nn.Sequential(
            nn.Conv3d(256+256, 256, kernel_size=3, padding=1),
            nn.InstanceNorm3d(256), nn.ReLU(inplace=True)
        )
        self.up3 = nn.ConvTranspose3d(
            in_channels=256,
            out_channels=128,
            kernel_size=2,
            stride=2
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(128+128, 128, kernel_size=3, padding=1),
            nn.InstanceNorm3d(128), nn.ReLU(inplace=True)
        )
        self.up2 = nn.ConvTranspose3d(
            in_channels=128,
            out_channels=64,
            kernel_size=2,
            stride=2
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(64 + 64, 64, kernel_size=3, padding=1),
            nn.InstanceNorm3d(64), nn.ReLU(inplace=True)
        )
        self.final = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=1, bias=False),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                64,
                64,
                kernel_size=3,
                padding=1,
                groups=64,
                bias=False,
            ),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Dropout3d(0.2),
            nn.Conv3d(64, 1, kernel_size=1, bias=True))

        self.coarse_head = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=1, bias=False),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                64,
                64,
                kernel_size=3,
                padding=1,
                groups=64,
                bias=False,
            ),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Dropout3d(0.2),
            nn.Conv3d(64, 1, kernel_size=1, bias=True))

    def forward(self, features):
        gated_f1, gated_f2, gated_f3, f4 = features
        d4 = self.up4(f4)
        d4 = torch.cat([d4, gated_f3], dim=1)
        d4 = self.conv4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, gated_f2], dim=1)
        d3 = self.conv3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, gated_f1], dim=1)
        d2 = self.conv2(d2)
        seg = self.final(d2)

        coarse_logits = self.coarse_head(d2)

        return seg, coarse_logits,d4,d3


class ROIPooling(nn.Module):
    def __init__(self, channels=[64, 128, 256, 512],
                 decoder_channels=[256, 128],
                 hidden_dim=256):
        super().__init__()

        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(ch, hidden_dim, kernel_size=1),
                nn.InstanceNorm3d(hidden_dim),
                nn.ReLU(inplace=True)
            ) for ch in channels
        ])

        self.decoder_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(ch, hidden_dim, kernel_size=1),
                nn.InstanceNorm3d(hidden_dim),
                nn.ReLU(inplace=True)
            ) for ch in decoder_channels
        ])
        self.scale_weights = nn.Parameter(torch.zeros(len(channels)))
        self.weight_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.ReLU()
        )

        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True)
        )

    def _attention_pool(self, proj, feat, coarse_prob):
        prob = F.interpolate(coarse_prob, size=feat.shape[2:],
                             mode='trilinear', align_corners=False)
        projected = proj(feat)                       # (B, hidden, D, H, W)
        flat = projected.flatten(2)                  # (B, hidden, N)
        prob_flat = prob.flatten(2)                  # (B, 1, N)

        prob_flat = prob_flat / (prob_flat.sum(dim=-1, keepdim=True) + 1e-6)
        return torch.sum(flat * prob_flat, dim=-1)   # (B, hidden)

    def forward(self, features, coarse_prob, decoder_feats=None):

        pooled_feats = []
        for proj, feat in zip(self.projectors, features):
            if feat.shape[2] > 16:
                feat = F.adaptive_avg_pool3d(feat, output_size=(16, 64, 64))
            pooled_feats.append(self._attention_pool(proj, feat, coarse_prob))

        stacked = torch.stack(pooled_feats, dim=1)   # (B, n_scales, hidden)
        weights = torch.softmax(
            self.weight_predictor(stacked).squeeze(-1) + self.scale_weights.view(1, -1),
            dim=1
        )
        roi_feature = torch.sum(stacked * weights.unsqueeze(-1), dim=1)  # (B, hidden)

        if decoder_feats is not None:
            dec_feats = []
            for proj, feat in zip(self.decoder_projectors, decoder_feats):
                dec_feats.append(self._attention_pool(proj, feat, coarse_prob))
            dec_feature = torch.stack(dec_feats, dim=0).mean(dim=0)      # (B, hidden)
            roi_feature = self.fuse(torch.cat([roi_feature, dec_feature], dim=1))
        return roi_feature


class TaskSelfAttentionInteraction(nn.Module):
    def __init__(self, dim=512, num_heads=4, dropout_rate=0.3):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads.")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.w_q = nn.Linear(self.dim, self.dim, bias=False)
        self.w_k = nn.Linear(self.dim, self.dim, bias=False)
        self.w_v = nn.Linear(self.dim, self.dim, bias=False)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)

        self.attn_dropout = nn.Dropout(float(dropout_rate))
        self.proj_dropout = nn.Dropout(float(dropout_rate))
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, f1, f2):
        # f1, f2: (B, D)
        tokens = torch.stack([f1, f2], dim=1)                 # (B, 2, D)
        B, N, _ = tokens.shape                                 # N = 2

        q = self.w_q(tokens).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.w_k(tokens).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.w_v(tokens).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # q, k, v: (B, heads, N, head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # (B, heads, N, N)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)                                # (B, heads, N, head_dim)
        out = out.permute(0, 2, 1, 3).reshape(B, N, self.dim)      # (B, N, D)
        out = self.proj_dropout(self.out_proj(out))
        out = self.norm(out + tokens)                              # 残差 + LayerNorm
        f1_new, f2_new = out[:, 0], out[:, 1]                      # 各 (B, D)
        return f1_new, f2_new

class ConditionalLinear(nn.Module):
    def __init__(self, num_in, num_out, n_steps):
        super(ConditionalLinear, self).__init__()
        self.num_out = num_out
        self.lin = nn.Linear(num_in, num_out)
        self.embed = nn.Embedding(n_steps, num_out)
        self.embed.weight.data.uniform_()

    def forward(self, x, t):
        out = self.lin(x)
        gamma = self.embed(t)
        out = gamma.view(-1, self.num_out) * out
        return out

def compute_kernel(x, y):
    x_size = x.size(0)
    y_size = y.size(0)
    dim = x.size(1)
    x = x.unsqueeze(1) # (x_size, 1, dim)
    y = y.unsqueeze(0) # (1, y_size, dim)
    tiled_x = x.expand(x_size, y_size, dim)
    tiled_y = y.expand(x_size, y_size, dim)
    kernel_input = (tiled_x - tiled_y).pow(2).mean(2)/float(dim)
    return torch.exp(-kernel_input) # (x_size, y_size)

def compute_mmd(x, y):
    x_kernel = compute_kernel(x, x)
    y_kernel = compute_kernel(y, y)
    xy_kernel = compute_kernel(x, y)
    mmd = x_kernel.mean() + y_kernel.mean() - 2*xy_kernel.mean()
    return mmd
