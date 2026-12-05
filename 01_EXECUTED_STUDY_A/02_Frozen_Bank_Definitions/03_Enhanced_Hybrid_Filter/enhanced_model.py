"""Verbatim definitions from 12_enhanced_p04_VC_RCNN_W5_E3_FiveDetectorBank_BOSS04_code.txt. No training entry point."""
from __future__ import annotations
import math
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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


def _atanh_scale(value: float) -> float:
    value = float(value)
    return 0.5 * math.log((1.0 + value) / (1.0 - value))


class AdaptiveAvgStdPool2d(nn.Module):
    """Global mean plus population standard deviation; no maximum outlier path."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x):
        mean = F.adaptive_avg_pool2d(x, (1, 1))
        second = F.adaptive_avg_pool2d(x * x, (1, 1))
        std = torch.sqrt(torch.clamp(second - mean * mean, min=0.0) + self.eps)
        return torch.cat([mean, std], dim=1)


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


class DetailPreservingDownsamplePP(nn.Module):
    """Three-path W5 downsampling: mean, signed detail, and local energy."""

    def __init__(
        self,
        channels: int,
        detail_scale: float = 0.10,
        energy_scale: float = 0.05,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.average = nn.AvgPool2d(2, 2)
        self.detail = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=2, padding=1,
                      groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.energy_projection = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.detail_scale_logit = nn.Parameter(
            torch.tensor(_atanh_scale(detail_scale), dtype=torch.float32)
        )
        self.energy_scale_logit = nn.Parameter(
            torch.tensor(_atanh_scale(energy_scale), dtype=torch.float32)
        )

    def residual_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.tanh(self.detail_scale_logit), torch.tanh(self.energy_scale_logit)

    def forward(self, x):
        mean_local = F.avg_pool2d(x, 3, stride=1, padding=1)
        centered = x - mean_local
        energy = torch.sqrt(
            F.avg_pool2d(centered * centered, 2, stride=2) + self.eps
        )
        detail_scale, energy_scale = self.residual_scales()
        return (
            self.average(x)
            + detail_scale * self.detail(x)
            + energy_scale * self.energy_projection(energy)
        )


class StatisticalMicroDenseRefiner(nn.Module):
    """Small dense local-statistics residual block used after early downsampling."""

    def __init__(
        self,
        channels: int,
        growth: int = 8,
        initial_scale: float = 0.10,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.channels = int(channels)
        self.growth = int(growth)
        self.eps = float(eps)
        self.seed = ConvBNReLU(2 * channels, growth, k=1, p=0)
        self.dense1 = ConvBNReLU(growth, growth, k=3, p=1)
        self.dense2 = ConvBNReLU(2 * growth, growth, k=3, p=1)
        self.project = nn.Sequential(
            nn.Conv2d(3 * growth, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.scale_logit = nn.Parameter(
            torch.tensor(_atanh_scale(initial_scale), dtype=torch.float32)
        )

    def residual_scale(self) -> torch.Tensor:
        return torch.tanh(self.scale_logit)

    def forward(self, x):
        local_mean = F.avg_pool2d(x, 3, stride=1, padding=1)
        centered = x - local_mean
        local_std = torch.sqrt(
            F.avg_pool2d(centered * centered, 3, stride=1, padding=1) + self.eps
        )
        z0 = self.seed(torch.cat([centered, local_std], dim=1))
        z1 = self.dense1(z0)
        z2 = self.dense2(torch.cat([z0, z1], dim=1))
        correction = self.project(torch.cat([z0, z1, z2], dim=1))
        return x + self.residual_scale() * correction


class ConstrainedHighPassBank(nn.Module):
    """Trainable 5x5 filters projected to exact zero-sum, unit-L1 kernels."""

    def __init__(
        self,
        count: int,
        tlu_threshold: float,
        sigma_window: int,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.count = int(count)
        self.tlu_threshold = float(tlu_threshold)
        self.sigma_window = int(sigma_window)
        self.eps = float(eps)
        initial = get_statistical_prediction_filters(normalize=True)[: self.count].clone()
        initial[:, :, 2, 2] = 0.0
        self.raw_weight = nn.Parameter(initial)
        mask = torch.ones((1, 1, 5, 5), dtype=torch.float32)
        mask[:, :, 2, 2] = 0.0
        self.register_buffer("off_center_mask", mask)

    def constrained_weight(self) -> torch.Tensor:
        off = self.raw_weight * self.off_center_mask
        center = -off.sum(dim=(2, 3), keepdim=True)
        center_mask = 1.0 - self.off_center_mask
        weight = off + center * center_mask
        return weight / weight.abs().sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)

    def forward(self, x):
        residual = F.conv2d(x, self.constrained_weight(), padding=2)
        pad = self.sigma_window // 2
        mu = F.avg_pool2d(residual, self.sigma_window, stride=1, padding=pad)
        mu2 = F.avg_pool2d(
            residual * residual, self.sigma_window, stride=1, padding=pad
        )
        std = torch.sqrt(torch.clamp(mu2 - mu * mu, min=0.0) + self.eps)
        normalized = residual / (std + self.eps)
        return torch.clamp(normalized, -self.tlu_threshold, self.tlu_threshold)


class LocalCooccurrenceRefiner(nn.Module):
    """Differentiable local pair-product statistics with a residual correction."""

    def __init__(self, channels: int, initial_scale: float = 0.05):
        super().__init__()
        self.channels = int(channels)
        self.extract = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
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
        z = torch.tanh(x)
        right = F.pad(z[:, :, :, 1:], (0, 1, 0, 0), mode="replicate")
        down = F.pad(z[:, :, 1:, :], (0, 0, 0, 1), mode="replicate")
        diag = F.pad(z[:, :, 1:, 1:], (0, 1, 0, 1), mode="replicate")
        anti = F.pad(z[:, :, 1:, :-1], (1, 0, 0, 1), mode="replicate")
        cooc = 0.25 * z * (right + down + diag + anti)
        return x + self.residual_scale() * self.extract(cooc)


class CompactCovarianceLogitBranch(nn.Module):
    """Low-rank second-order spatial statistics added as a bounded logit branch."""

    def __init__(
        self,
        in_channels: int,
        rank: int = 16,
        hidden: int = 64,
        initial_scale: float = 0.10,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.rank = int(rank)
        self.eps = float(eps)
        self.project = nn.Conv2d(in_channels, rank, 1, bias=False)
        tri = torch.triu_indices(rank, rank)
        self.register_buffer("tri_rows", tri[0])
        self.register_buffer("tri_cols", tri[1])
        feature_dim = rank * (rank + 1) // 2
        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(hidden, 1),
        )
        self.scale_logit = nn.Parameter(
            torch.tensor(_atanh_scale(initial_scale), dtype=torch.float32)
        )

    def residual_scale(self) -> torch.Tensor:
        return torch.tanh(self.scale_logit)

    def forward(self, x):
        z = self.project(x).float().flatten(2)
        z = z - z.mean(dim=2, keepdim=True)
        denom = max(z.shape[2] - 1, 1)
        covariance = torch.bmm(z, z.transpose(1, 2)) / float(denom)
        vector = covariance[:, self.tri_rows, self.tri_cols]
        vector = torch.sign(vector) * torch.sqrt(torch.abs(vector) + self.eps)
        return self.residual_scale() * self.head(vector)


@contextmanager
def suspend_batchnorm_running_stats(module: nn.Module):
    """Prevent the checkpoint recomputation from updating BN state twice."""
    modules = [item for item in module.modules() if isinstance(item, nn.BatchNorm2d)]
    original = [item.track_running_stats for item in modules]
    try:
        for item in modules:
            item.track_running_stats = False
        yield
    finally:
        for item, value in zip(modules, original):
            item.track_running_stats = value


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
