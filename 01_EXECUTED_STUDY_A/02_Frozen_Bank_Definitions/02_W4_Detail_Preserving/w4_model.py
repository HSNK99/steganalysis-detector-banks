"""W4 detector definition for H51-P3 stage-06 response extraction.

Verbatim class and function definitions extracted from the audited core
VC_RCNN_W5_E3_BOSS02_BOWS2_Complete.py under preset W4_BASELINE:
signed+absolute residual, DetailPreservingDownsample(stages 1-2),
AdaptiveConcatPool2d, and NO learnable high-pass filters.
No training entry point.
"""
from __future__ import annotations
import math
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F

def _normalize_kernel_l1(k: torch.Tensor) -> torch.Tensor:
    s = k.abs().sum()
    return k / s if s > 0 else k

def _place_line_kernel(values, direction="h", mode="short") -> torch.Tensor:
    k = torch.zeros((5, 5), dtype=torch.float32)
    values = torch.tensor(values, dtype=torch.float32)
    if mode == "short":
        idx = [1, 2, 3]
    elif mode == "long":
        idx = [0, 2, 4]
    elif mode == "full":
        idx = [0, 1, 2, 3, 4]
    else:
        raise ValueError("mode must be short, long, or full")
    if direction == "h":
        for col, value in zip(idx, values):
            k[2, col] = value
    elif direction == "v":
        for row, value in zip(idx, values):
            k[row, 2] = value
    elif direction == "d":
        for pos, value in zip(idx, values):
            k[pos, pos] = value
    elif direction == "ad":
        for pos, value in zip(idx, values):
            k[pos, 4 - pos] = value
    else:
        raise ValueError("direction must be h, v, d, or ad")
    return k

def get_statistical_prediction_filters(normalize: bool = True) -> torch.Tensor:
    kernels = []

    def add(k):
        tensor = torch.tensor(k, dtype=torch.float32) if not isinstance(k, torch.Tensor) else k.clone().float()
        kernels.append(_normalize_kernel_l1(tensor) if normalize else tensor)

    add(_place_line_kernel([-0.5, 1.0, -0.5], "h", "short"))
    add(_place_line_kernel([-0.5, 1.0, -0.5], "v", "short"))
    add(_place_line_kernel([-0.5, 1.0, -0.5], "d", "short"))
    add(_place_line_kernel([-0.5, 1.0, -0.5], "ad", "short"))
    add([[0, 0, 0, 0, 0], [0, 0, -0.25, 0, 0], [0, -0.25, 1.0, -0.25, 0], [0, 0, -0.25, 0, 0], [0, 0, 0, 0, 0]])
    add([[0, 0, 0, 0, 0], [0, -0.125, -0.125, -0.125, 0], [0, -0.125, 1.0, -0.125, 0], [0, -0.125, -0.125, -0.125, 0], [0, 0, 0, 0, 0]])
    add(_place_line_kernel([-0.5, 1.0, -0.5], "h", "long"))
    add(_place_line_kernel([-0.5, 1.0, -0.5], "v", "long"))
    add(_place_line_kernel([-0.5, 1.0, -0.5], "d", "long"))
    add(_place_line_kernel([-0.5, 1.0, -0.5], "ad", "long"))
    add(_place_line_kernel([-0.25, -0.25, 1.0, -0.25, -0.25], "h", "full"))
    add(_place_line_kernel([-0.25, -0.25, 1.0, -0.25, -0.25], "v", "full"))
    add(_place_line_kernel([0.25, -0.75, 1.0, -0.75, 0.25], "h", "full"))
    add(_place_line_kernel([0.25, -0.75, 1.0, -0.75, 0.25], "v", "full"))
    add(_place_line_kernel([0.25, -0.75, 1.0, -0.75, 0.25], "d", "full"))
    add(_place_line_kernel([0.25, -0.75, 1.0, -0.75, 0.25], "ad", "full"))
    return torch.stack(kernels, dim=0).unsqueeze(1)

class StatisticalResidualFrontEnd(nn.Module):
    def __init__(
        self,
        in_channels=1,
        tlu_threshold=3.0,
        sigma_window=3,
        eps=1e-4,
        normalize_kernels=True,
        trainable=False,
    ):
        super().__init__()
        if sigma_window % 2 == 0:
            raise ValueError("sigma_window must be odd")
        kernels = get_statistical_prediction_filters(normalize=normalize_kernels)
        self.conv = nn.Conv2d(
            in_channels, kernels.shape[0], kernel_size=5, stride=1, padding=2, bias=False
        )
        if in_channels != 1:
            kernels = kernels.repeat(1, in_channels, 1, 1) / float(in_channels)
        with torch.no_grad():
            self.conv.weight.copy_(kernels)
        self.conv.weight.requires_grad = trainable
        self.tlu_threshold = float(tlu_threshold)
        self.sigma_window = int(sigma_window)
        self.eps = float(eps)

    def local_variance_normalize(self, residual):
        pad = self.sigma_window // 2
        mu = F.avg_pool2d(residual, self.sigma_window, stride=1, padding=pad)
        mu2 = F.avg_pool2d(residual * residual, self.sigma_window, stride=1, padding=pad)
        var = torch.clamp(mu2 - mu * mu, min=0.0)
        std = torch.sqrt(var + self.eps)
        return residual / (std + self.eps)

    def forward(self, x):
        residual = self.conv(x)
        normalized = self.local_variance_normalize(residual)
        return torch.clamp(normalized, -self.tlu_threshold, self.tlu_threshold)

def _atanh_scale(value: float) -> float:
    value = float(value)
    return 0.5 * math.log((1.0 + value) / (1.0 - value))

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, k, stride=s, padding=p, groups=groups, bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(ch, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))

class ResidualBlock(nn.Module):
    def __init__(self, ch, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = SEBlock(ch) if use_se else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out) + x
        return self.relu(out)

class AdaptiveConcatPool2d(nn.Module):
    def __init__(self):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d((1, 1))
        self.max = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        return torch.cat([self.avg(x), self.max(x)], dim=1)

class DetailPreservingDownsample(nn.Module):
    """Audited W4 average path plus signed learnable detail correction."""

    def __init__(self, channels: int, initial_scale: float = 0.10):
        super().__init__()
        self.channels = int(channels)
        self.average = nn.AvgPool2d(2, 2)
        self.detail = nn.Sequential(
            nn.Conv2d(
                channels, channels, 3, stride=2, padding=1,
                groups=channels, bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.scale_logit = nn.Parameter(
            torch.tensor(_atanh_scale(initial_scale), dtype=torch.float32)
        )

    def residual_scale(self) -> torch.Tensor:
        return torch.tanh(self.scale_logit)

    def forward(self, x):
        return self.average(x) + self.residual_scale() * self.detail(x)

def checkpoint_backbone_stage(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Recompute a stage in backward while retaining one BN-state update only."""
    def stage_forward(tensor):
        # Reentrant checkpoint runs the first call under no_grad and the
        # backward recomputation with gradients enabled.
        if torch.is_grad_enabled():
            with suspend_batchnorm_running_stats(module):
                return module(tensor)
        return module(tensor)

    return checkpoint(
        stage_forward,
        x,
        use_reentrant=True,
        preserve_rng_state=True,
    )

class hsnnet(nn.Module):
    def __init__(self, c: CFG):
        super().__init__()
        self.cfg_preset = c.experiment_preset
        self.frontend = StatisticalResidualFrontEnd(
            1, c.tlu_threshold, c.sigma_window, 1e-4,
            c.normalize_kernels, c.frontend_trainable,
        )
        self.learnable_frontend = (
            ConstrainedHighPassBank(
                c.learnable_filter_count,
                c.tlu_threshold,
                c.sigma_window,
            )
            if c.learnable_filter_count > 0
            else None
        )
        residual_channels = 16 + int(c.learnable_filter_count)
        frontend_channels = residual_channels * (
            2 if c.use_signed_absolute_residual else 1
        )
        self.use_signed_absolute_residual = bool(c.use_signed_absolute_residual)
        # E3 adds full-resolution residual maps. Checkpointing only the deep
        # backbone stages lowers peak activation memory while preserving the
        # physical batch, architecture, optimizer batch, and one BN update.
        self.activation_checkpointing_stages = (
            (2, 3, 4, 5) if c.learnable_filter_count > 0 else ()
        )

        self.stem = nn.Sequential(
            ConvBNReLU(frontend_channels, 32),
            ResidualBlock(32),
        )
        self.stage2 = nn.Sequential(
            ConvBNReLU(32, 64), ResidualBlock(64), ResidualBlock(64)
        )
        self.stage3 = nn.Sequential(
            ConvBNReLU(64, 128), ResidualBlock(128), ResidualBlock(128)
        )
        self.stage4 = nn.Sequential(
            ConvBNReLU(128, 256), ResidualBlock(256), ResidualBlock(256)
        )
        self.stage5 = nn.Sequential(ConvBNReLU(256, 384), ResidualBlock(384))

        self.pool = (
            AdaptiveAvgStdPool2d()
            if c.use_global_std_pool
            else AdaptiveConcatPool2d()
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(384 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(256, 1),
        )

        detail_stages = (
            set(int(stage) for stage in c.detail_downsample_stages)
            if c.use_detail_preserving_downsampling else set()
        )

        def build_downsample(stage: int, channels: int):
            if stage not in detail_stages:
                return nn.AvgPool2d(2, 2)
            if c.use_detaildown_pp:
                return DetailPreservingDownsamplePP(
                    channels,
                    c.detaildown_pp_detail_scale,
                    c.detaildown_pp_energy_scale,
                )
            return DetailPreservingDownsample(
                channels, c.detail_downsample_initial_scale
            )

        self.downsample1 = build_downsample(1, 32)
        self.downsample2 = build_downsample(2, 64)
        self.downsample3 = nn.AvgPool2d(2, 2)
        self.downsample4 = nn.AvgPool2d(2, 2)

        micro_stages = (
            set(int(stage) for stage in c.micro_dense_stages)
            if c.use_statistical_micro_dense else set()
        )
        self.micro_dense1 = (
            StatisticalMicroDenseRefiner(
                32, c.micro_dense_growth, c.micro_dense_initial_scale
            ) if 1 in micro_stages else nn.Identity()
        )
        self.micro_dense2 = (
            StatisticalMicroDenseRefiner(
                64, c.micro_dense_growth, c.micro_dense_initial_scale
            ) if 2 in micro_stages else nn.Identity()
        )

        cooc_stages = (
            set(int(stage) for stage in c.cooccurrence_stages)
            if c.use_local_cooccurrence else set()
        )
        self.cooc1 = (
            LocalCooccurrenceRefiner(32, c.cooccurrence_initial_scale)
            if 1 in cooc_stages else nn.Identity()
        )
        self.cooc2 = (
            LocalCooccurrenceRefiner(64, c.cooccurrence_initial_scale)
            if 2 in cooc_stages else nn.Identity()
        )

        self.covariance_branch = (
            CompactCovarianceLogitBranch(
                384,
                c.covariance_rank,
                c.covariance_hidden,
                c.covariance_initial_scale,
            ) if c.use_covariance_branch else None
        )

    def _run_stage(self, stage_number: int, module: nn.Module, x: torch.Tensor):
        if (
            self.training
            and torch.is_grad_enabled()
            and stage_number in self.activation_checkpointing_stages
        ):
            return checkpoint_backbone_stage(module, x)
        return module(x)

    def forward(self, x):
        residual = self.frontend(x)
        if self.learnable_frontend is not None:
            residual = torch.cat([residual, self.learnable_frontend(x)], dim=1)
        if self.use_signed_absolute_residual:
            residual = torch.cat([residual, torch.abs(residual)], dim=1)
        x = self.stem(residual)
        x = self.cooc1(self.micro_dense1(self.downsample1(x)))
        x = self._run_stage(2, self.stage2, x)
        x = self.cooc2(self.micro_dense2(self.downsample2(x)))
        x = self._run_stage(3, self.stage3, x)
        x = self.downsample3(x)
        x = self._run_stage(4, self.stage4, x)
        x = self.downsample4(x)
        x = self._run_stage(5, self.stage5, x)
        main_logit = self.head(self.pool(x))
        if self.covariance_branch is not None:
            main_logit = main_logit + self.covariance_branch(x).to(main_logit.dtype)
        return main_logit
