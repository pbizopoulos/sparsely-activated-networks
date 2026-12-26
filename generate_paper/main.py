#!/usr/bin/env python3
# Copyright (c) 2026- Paschalis Bizopoulos
"""Sparsely activated networks."""

from __future__ import annotations

import os
from collections.abc import Iterable
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NamedTuple, cast, override

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from manuscript import compile_pdf
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Wedge
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde
from torch import nn, optim
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import SubsetRandomSampler
from torchvision.datasets import MNIST, FakeData, FashionMNIST
from torchvision.transforms import ToTensor

import wfdb

if TYPE_CHECKING:
    from collections.abc import Sequence

RUNTIME_DIR = Path(
    os.environ.get(
        "FLAKE_ARTIFACT_DIR",
        Path.home()
        / ("github.com/pbizopoulos/sparsely-activated-networks/generate_paper/tmp"),
    )
)
_RESOURCE_PATH = Path(__file__).resolve().parent


def _accuracy(correct: int, total: int) -> float:
    """Compute classification accuracy for a nonempty evaluation set."""
    if total == 0:
        msg = "Cannot compute accuracy for an empty evaluation set"
        raise ValueError(msg)
    return 100 * correct / total


def _extrema_1d(input_: torch.Tensor, minimum_extrema_distance: int) -> torch.Tensor:
    extrema_primary = torch.zeros_like(input_)
    dx = input_[:, :, 1:] - input_[:, :, :-1]
    dx_padright_greater = functional.pad(dx, [0, 1]) > 0
    dx_padleft_less = functional.pad(dx, [1, 0]) <= 0
    sign = (1 - torch.sign(input_)).bool()
    valleys = dx_padright_greater & dx_padleft_less & sign
    peaks = ~dx_padright_greater & ~dx_padleft_less & ~sign
    extrema = peaks | valleys
    extrema.squeeze_(1)
    for index, (x_, e_) in enumerate(zip(input_, extrema, strict=True)):
        extrema_indices = torch.nonzero(e_, as_tuple=False)
        extrema_indices_indices = torch.argsort(abs(x_[0, e_]), 0, descending=True)
        extrema_indices_sorted = extrema_indices[extrema_indices_indices][:, 0]
        extrema_is_secondary = torch.zeros_like(
            extrema_indices_indices,
            dtype=torch.bool,
        )
        for index_, extrema_index in enumerate(extrema_indices_sorted):
            if not extrema_is_secondary[index_]:
                extrema_indices_r = (
                    extrema_indices_sorted >= extrema_index - minimum_extrema_distance
                )
                extrema_indices_l = (
                    extrema_indices_sorted <= extrema_index + minimum_extrema_distance
                )
                extrema_indices_m = extrema_indices_r & extrema_indices_l
                extrema_is_secondary = extrema_is_secondary | extrema_indices_m
                extrema_is_secondary[index_] = False
        extrema_primary_indices = extrema_indices_sorted[~extrema_is_secondary]
        extrema_primary[index, :, extrema_primary_indices] = x_[
            0,
            extrema_primary_indices,
        ]
    return extrema_primary


class Extrema1D(nn.Module):
    """Select signed extrema from a one-dimensional signal."""

    def __init__(self, minimum_extrema_distance: int) -> None:
        """Set the exclusion distance around each selected extremum."""
        super().__init__()
        self.minimum_extrema_distance = minimum_extrema_distance

    @override
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """Keep the strongest separated peaks and valleys."""
        return _extrema_1d(input_, self.minimum_extrema_distance)


def _extrema_2d(
    input_: torch.Tensor,
    minimum_extrema_distance: list[int],
) -> torch.Tensor:
    extrema_primary = torch.zeros_like(input_)
    dx = input_[:, :, :, 1:] - input_[:, :, :, :-1]
    dy = input_[:, :, 1:, :] - input_[:, :, :-1, :]
    dx_padright_greater = functional.pad(dx, [0, 1, 0, 0]) > 0
    dx_padleft_less = functional.pad(dx, [1, 0, 0, 0]) <= 0
    dy_padright_greater = functional.pad(dy, [0, 0, 0, 1]) > 0
    dy_padleft_less = functional.pad(dy, [0, 0, 1, 0]) <= 0
    sign = (1 - torch.sign(input_)).bool()
    valleys_x = dx_padright_greater & dx_padleft_less & sign
    valleys_y = dy_padright_greater & dy_padleft_less & sign
    peaks_x = ~dx_padright_greater & ~dx_padleft_less & ~sign
    peaks_y = ~dy_padright_greater & ~dy_padleft_less & ~sign
    peaks = peaks_x & peaks_y
    valleys = valleys_x & valleys_y
    extrema = peaks | valleys
    extrema.squeeze_(1)
    for index, (x_, e_) in enumerate(zip(input_, extrema, strict=True)):
        extrema_indices = torch.nonzero(e_, as_tuple=False)
        extrema_indices_indices = torch.argsort(abs(x_[0, e_]), 0, descending=True)
        extrema_indices_sorted = extrema_indices[extrema_indices_indices]
        extrema_is_secondary = torch.zeros_like(
            extrema_indices_indices,
            dtype=torch.bool,
        )
        for index_, (extrema_index_x, extrema_index_y) in enumerate(
            extrema_indices_sorted,
        ):
            if not extrema_is_secondary[index_]:
                extrema_indices_r = (
                    extrema_indices_sorted[:, 0]
                    >= extrema_index_x - minimum_extrema_distance[0]
                )
                extrema_indices_l = (
                    extrema_indices_sorted[:, 0]
                    <= extrema_index_x + minimum_extrema_distance[0]
                )
                extrema_indices_t = (
                    extrema_indices_sorted[:, 1]
                    >= extrema_index_y - minimum_extrema_distance[1]
                )
                extrema_indices_b = (
                    extrema_indices_sorted[:, 1]
                    <= extrema_index_y + minimum_extrema_distance[1]
                )
                extrema_indices_m = (
                    extrema_indices_r
                    & extrema_indices_l
                    & extrema_indices_t
                    & extrema_indices_b
                )
                extrema_is_secondary = extrema_is_secondary | extrema_indices_m
                extrema_is_secondary[index_] = False
        extrema_primary_indices = extrema_indices_sorted[~extrema_is_secondary]
        for extrema_primary_index in extrema_primary_indices:
            extrema_primary[
                index,
                :,
                extrema_primary_index[0],
                extrema_primary_index[1],
            ] = x_[0, extrema_primary_index[0], extrema_primary_index[1]]
    return extrema_primary


class Extrema2D(nn.Module):
    """Select signed extrema from a two-dimensional feature map."""

    def __init__(self, minimum_extrema_distance: list[int]) -> None:
        """Set the exclusion distance along each spatial axis."""
        super().__init__()
        self.minimum_extrema_distance = minimum_extrema_distance

    @override
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """Keep the strongest separated peaks and valleys."""
        return _extrema_2d(input_, self.minimum_extrema_distance)


def _retain_values(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Keep the original signs at positions chosen by magnitude."""
    return torch.zeros_like(values).scatter(-1, indices, values.gather(-1, indices))


class ExtremaPoolIndices1D(nn.Module):
    """Sparsify signals using absolute-value max pooling."""

    def __init__(self, pool_size: int) -> None:
        """Set the width of each pooling window."""
        super().__init__()
        self.pool_size = pool_size

    @override
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """Keep the signed value with the largest magnitude in each window."""
        _, indices = functional.max_pool1d(
            abs(input_), self.pool_size, return_indices=True
        )
        return _retain_values(input_, indices)


class ExtremaPoolIndices2D(nn.Module):
    """Sparsify feature maps using absolute-value max pooling."""

    def __init__(self, pool_size: int) -> None:
        """Set the side length of each pooling window."""
        super().__init__()
        self.pool_size = pool_size

    @override
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """Retain signed activations at the selected pooling indices."""
        _, indices = functional.max_pool2d(
            abs(input_), self.pool_size, return_indices=True
        )
        return _retain_values(input_.flatten(-2), indices.flatten(-2)).view_as(input_)


class SAN1d(nn.Module):
    """Reconstruct signals using learned kernels and sparse activations."""

    def __init__(
        self,
        kernel_sizes: list[int],
        sparse_activations: list[nn.Module],
    ) -> None:
        """Pair each one-dimensional kernel with its activation module."""
        super().__init__()
        self.sparse_activations = nn.ModuleList(sparse_activations)
        self.weights_kernels = nn.ParameterList(
            [
                nn.Parameter(0.1 * torch.ones(kernel_size))
                for kernel_size in kernel_sizes
            ],
        )

    @override
    def forward(
        self, batch_x: torch.Tensor, *, activations: list[torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Sum the signal reconstructions from all kernels."""
        reconstructions_sum = torch.zeros_like(batch_x)
        for sparse_activation, weights_kernel in zip(
            self.sparse_activations,
            self.weights_kernels,
            strict=True,
        ):
            similarity = functional.conv1d(
                batch_x,
                weights_kernel.unsqueeze(0).unsqueeze(0),
                padding="same",
            )
            activation = sparse_activation(similarity)
            if activations is not None:
                activations.append(activation)
            reconstructions_sum = reconstructions_sum + functional.conv1d(
                activation,
                weights_kernel.unsqueeze(0).unsqueeze(0),
                padding="same",
            )
        return reconstructions_sum


class SAN2d(nn.Module):
    """Reconstruct images using learned kernels and sparse activations."""

    def __init__(
        self,
        kernel_sizes: list[int],
        sparse_activations: list[nn.Module],
    ) -> None:
        """Pair each square kernel with its activation module."""
        super().__init__()
        self.sparse_activations = nn.ModuleList(sparse_activations)
        self.weights_kernels = nn.ParameterList(
            [
                nn.Parameter(0.1 * torch.ones(kernel_size, kernel_size))
                for kernel_size in kernel_sizes
            ],
        )

    @override
    def forward(
        self, batch_x: torch.Tensor, *, activations: list[torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Sum the image reconstructions from all kernels."""
        reconstructions_sum = torch.zeros_like(batch_x)
        for sparse_activation, weights_kernel in zip(
            self.sparse_activations,
            self.weights_kernels,
            strict=True,
        ):
            similarity = functional.conv2d(
                batch_x,
                weights_kernel.unsqueeze(0).unsqueeze(0),
                padding="same",
            )
            activation = sparse_activation(similarity)
            if activations is not None:
                activations.append(activation)
            reconstructions_sum = reconstructions_sum + functional.conv2d(
                activation,
                weights_kernel.unsqueeze(0).unsqueeze(0),
                padding="same",
            )
        return reconstructions_sum


class TopKAbsolutes1D(nn.Module):
    """Select the largest signal activations by magnitude."""

    def __init__(self, topk: int) -> None:
        """Set the number of activations to retain per signal."""
        super().__init__()
        self.topk = topk

    @override
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """Keep the signed values of the strongest activations."""
        return _retain_values(input_, torch.topk(abs(input_), self.topk).indices)


class TopKAbsolutes2D(nn.Module):
    """Select the largest image activations by magnitude."""

    def __init__(self, topk: int) -> None:
        """Set the number of activations to retain per image."""
        super().__init__()
        self.topk = topk

    @override
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """Keep the strongest signed activations across spatial locations."""
        values = input_.flatten(1)
        return _retain_values(
            values, torch.topk(abs(values), self.topk).indices
        ).view_as(input_)


class _CNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 3, 5)
        self.conv2 = nn.Conv1d(3, 16, 5)
        self.fc1 = nn.Linear(656, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    @override
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        out = functional.relu(self.conv1(input_))
        out = functional.max_pool1d(out, 2)
        out = functional.relu(self.conv2(out))
        out = functional.max_pool1d(out, 2)
        out = out.view(out.size(0), -1)
        out = functional.relu(self.fc1(out))
        out = functional.relu(self.fc2(out))
        output: torch.Tensor = cast("torch.Tensor", self.fc3(out))
        return output


class _FNN(nn.Module):
    def __init__(self, num_classes: int, sample_data_shape: Sequence[int]) -> None:
        super().__init__()
        self.fc = nn.Linear(sample_data_shape[0] * sample_data_shape[0], num_classes)

    @override
    def forward(self, batch_x: torch.Tensor) -> torch.Tensor:
        batch_x = batch_x.view(batch_x.shape[0], -1)
        output: torch.Tensor = cast("torch.Tensor", self.fc(batch_x))
        return output


class _PhysionetDataset(Dataset[tuple[torch.Tensor, int | torch.Tensor]]):
    def __init__(
        self,
        dataset_name: str,
        train_validation_test: str,
        *,
        dataset_dir: Path,
        smoke: bool,
    ) -> None:
        if smoke:
            signal = torch.randn(12000)
        else:
            dataset_dir_path = dataset_dir / dataset_name
            if not dataset_dir_path.exists():
                record_name = wfdb.get_record_list(f"{dataset_name}/1.0.0")[0]
                wfdb.dl_database(
                    dataset_name,
                    dataset_dir_path.as_posix(),
                    records=[record_name],
                    annotators=None,
                )
            file_name = next(iter(dataset_dir_path.glob("*.hea"))).stem
            records = wfdb.rdrecord(dataset_dir_path / file_name)
            signal = torch.tensor(records.p_signal[:12000, 0], dtype=torch.float)
        samples = {
            "train": slice(6000),
            "validation": slice(6000, 8000),
            "test": slice(8000, None),
        }[train_validation_test]
        self.signal = signal[samples].reshape((-1, 1, 1000))

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        out = self.signal[index] - self.signal[index].mean()
        out /= out.std()
        return (out, 0)

    def __len__(self) -> int:
        return self.signal.shape[0]


class _UCIEpilepsy(Dataset[tuple[torch.Tensor, int | torch.Tensor]]):
    def __init__(self, train_validation_test: str) -> None:
        dataset = pd.read_csv(_RESOURCE_PATH / "data.csv")
        dataset["y"] = dataset["y"].replace(3, 2)
        dataset["y"] = dataset["y"].replace(4, 3)
        dataset["y"] = dataset["y"].replace(5, 3)
        data_all = dataset.drop(columns=["Unnamed: 0", "y"])
        data_max = data_all.max().max()
        data_min = data_all.min().min()
        data_all = 2 * (data_all - data_min) / (data_max - data_min) - 1
        classes_all = dataset["y"]
        last_train_index = int(data_all.shape[0] * 0.76)
        last_validation_index = int(data_all.shape[0] * 0.88)
        rows = {
            "train": slice(last_train_index),
            "validation": slice(last_train_index, last_validation_index),
            "test": slice(last_validation_index, None),
        }[train_validation_test]
        self.signal = torch.tensor(
            data_all.iloc[rows].to_numpy(), dtype=torch.float
        ).unsqueeze(1)
        self.classes = torch.tensor(classes_all.iloc[rows].to_numpy()) - 1

    @override
    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.signal[index], self.classes[index])

    def __len__(self) -> int:
        return self.classes.shape[0]


_SIGNAL_ACTIVATIONS = (
    nn.Identity,
    nn.ReLU,
    TopKAbsolutes1D,
    ExtremaPoolIndices1D,
    Extrema1D,
)
_IMAGE_ACTIVATIONS = (
    nn.Identity,
    nn.ReLU,
    TopKAbsolutes2D,
    ExtremaPoolIndices2D,
    Extrema2D,
)
_ACTIVATION_NAMES = (
    "Identity",
    "ReLU",
    "top-k absolutes",
    "Extrema-Pool indices",
    "Extrema",
)


def _activation(
    kind: type[nn.Module], size: int, width: int, *, border: int
) -> nn.Module:
    """Set each activation's density for a signal or a square image."""
    if kind is TopKAbsolutes1D:
        return kind(width // size)
    if kind is TopKAbsolutes2D:
        return kind((width // size) ** 2)
    if kind is Extrema1D:
        return kind(max(1, size - border))
    if kind is Extrema2D:
        return kind([max(1, size - border)] * 2)
    if kind in (nn.Identity, nn.ReLU):
        return kind()
    return kind(size)


def _save_kernel_response_1d(
    signal: torch.Tensor,
    weights_kernel: torch.Tensor,
    activations: torch.Tensor,
    figure_prefix: str,
    weights_index: int,
) -> None:
    """Plot one kernel's similarity, sparse activations and reconstruction."""
    similarity = functional.conv1d(
        signal.unsqueeze(0).unsqueeze(0),
        weights_kernel.unsqueeze(0).unsqueeze(0),
        padding="same",
    )[0, 0]
    _, ax = plt.subplots()
    ax.tick_params(labelbottom=False, labelleft=False)
    plt.grid(visible=True)
    plt.autoscale(enable=True, axis="x", tight=True)
    plt.plot(similarity.cpu().detach().numpy(), "g")
    plt.savefig(
        f"{figure_prefix}-similarity-{weights_index}.png",
    )
    plt.close()
    _, ax = plt.subplots()
    ax.tick_params(labelbottom=False, labelleft=False)
    plt.grid(visible=True)
    plt.autoscale(enable=True, axis="x", tight=True)
    peaks = torch.nonzero(activations, as_tuple=False)[:, 0]
    plt.plot(similarity.cpu().detach().numpy(), "g", alpha=0.5)
    if peaks.shape[0] != 0:
        plt.stem(
            peaks.cpu().detach().numpy(),
            activations[peaks.cpu().detach().numpy()].cpu().detach().numpy(),
            linefmt="c",
            basefmt=" ",
        )
    plt.savefig(
        f"{figure_prefix}-activations-{weights_index}.png",
    )
    plt.close()
    reconstruction_ = functional.conv1d(
        activations.unsqueeze(0).unsqueeze(0),
        weights_kernel.unsqueeze(0).unsqueeze(0),
        padding="same",
    )[0, 0]
    _, ax = plt.subplots()
    ax.tick_params(labelbottom=False, labelleft=False)
    plt.grid(visible=True)
    plt.autoscale(enable=True, axis="x", tight=True)
    reconstruction = reconstruction_.cpu().detach().numpy()
    lefts = peaks - weights_kernel.shape[0] / 2
    rights = peaks + weights_kernel.shape[0] / 2
    if weights_kernel.shape[0] % 2 == 1:
        rights += 1
    step = np.zeros_like(reconstruction, dtype=bool)
    lefts[lefts < 0] = 0
    rights[rights > reconstruction.shape[0]] = reconstruction.shape[0]
    for left, right in zip(lefts, rights, strict=True):
        step[int(left) : int(right)] = True
    pos_signal = reconstruction.copy()
    neg_signal = reconstruction.copy()
    pos_signal[step] = np.nan
    neg_signal[~step] = np.nan
    plt.plot(pos_signal)
    plt.plot(neg_signal, color="r")
    plt.ylim((float(signal.min()), float(signal.max())))
    plt.savefig(
        f"{figure_prefix}-reconstruction-{weights_index}.png",
    )
    plt.close()


def _save_images_1d(
    signal: torch.Tensor,
    dataset_prefix: Path,
    model: SAN1d,
    sparse_activation_name: str,
    xlim_weight: int,
) -> None:
    model = model.to("cpu")
    figure_prefix = (
        f"{dataset_prefix}-{sparse_activation_name}-1d-{len(model.weights_kernels)}"
    )
    _, ax = plt.subplots()
    ax.tick_params(labelbottom=False, labelleft=False)
    plt.grid(visible=True)
    plt.autoscale(enable=True, axis="x", tight=True)
    plt.plot(signal.cpu().detach().numpy())
    plt.ylim((float(signal.min()), float(signal.max())))
    plt.savefig(
        f"{figure_prefix}-signal.png",
    )
    plt.close()
    model.eval()
    with torch.no_grad():
        kernel_activations: list[torch.Tensor] = []
        reconstructed = model(
            signal.unsqueeze(0).unsqueeze(0), activations=kernel_activations
        )
        activations_stack = torch.stack(kernel_activations, 1)
        for weights_index, (weights_kernel, activations) in enumerate(
            zip(model.weights_kernels, activations_stack[0, :, 0], strict=True),
        ):
            _, ax = plt.subplots(figsize=(2, 2.2))
            ax.tick_params(labelbottom=False, labelleft=False)
            ax.xaxis.get_offset_text().set_visible(False)
            ax.yaxis.get_offset_text().set_visible(False)
            plt.grid(visible=True)
            plt.autoscale(enable=True, axis="x", tight=True)
            plt.plot(weights_kernel.cpu().detach().numpy(), "r")
            plt.xlim((0, xlim_weight))
            if dataset_prefix.name == "apnea-ecg":
                plt.ylabel(sparse_activation_name, fontsize=20)
            if sparse_activation_name == "relu":
                plt.title(dataset_prefix.name, fontsize=20)
            plt.savefig(
                f"{figure_prefix}-kernel-{weights_index}.png",
            )
            plt.close()
            _save_kernel_response_1d(
                signal,
                weights_kernel,
                activations,
                figure_prefix,
                weights_index,
            )
        _, ax = plt.subplots()
        ax.tick_params(labelbottom=False, labelleft=False)
        plt.grid(visible=True)
        plt.autoscale(enable=True, axis="x", tight=True)
        plt.plot(signal.cpu().detach().numpy(), alpha=0.5)
        plt.plot(reconstructed[0, 0].cpu().detach().numpy(), "r")
        plt.ylim((float(signal.min()), float(signal.max())))
        plt.savefig(
            f"{figure_prefix}-reconstructed.png",
        )
        plt.close()


def _save_images_2d(
    image: torch.Tensor,
    dataset_prefix: Path,
    model: SAN2d,
    sparse_activation_name: str,
) -> None:
    model = model.to("cpu")
    figure_prefix = (
        f"{dataset_prefix}-{sparse_activation_name}-2d-{len(model.weights_kernels)}"
    )
    plt.figure()
    plt.xticks([])
    plt.yticks([])
    plt.imshow(image.cpu().detach().numpy(), cmap="twilight", vmin=-2, vmax=2)
    plt.savefig(
        f"{figure_prefix}-signal.png",
    )
    plt.close()
    model.eval()
    with torch.no_grad():
        kernel_activations: list[torch.Tensor] = []
        reconstructed = model(
            image.unsqueeze(0).unsqueeze(0), activations=kernel_activations
        )
        activations_stack = torch.stack(kernel_activations, 1)
        for weights_index, (weights_kernel, activations) in enumerate(
            zip(model.weights_kernels, activations_stack[0, :, 0], strict=True),
        ):
            plt.figure(figsize=(4.8 / 2, 4.8 / 2))
            plt.imshow(
                weights_kernel.flip(0).flip(1).cpu().detach().numpy(),
                cmap="twilight",
                vmin=-2 * abs(weights_kernel).max(),
                vmax=2 * abs(weights_kernel).max(),
            )
            plt.xticks([])
            plt.yticks([])
            plt.savefig(
                f"{figure_prefix}-kernel-{weights_index}.png",
            )
            plt.close()
            similarity = functional.conv2d(
                image.unsqueeze(0).unsqueeze(0),
                weights_kernel.unsqueeze(0).unsqueeze(0),
                padding="same",
            )[0, 0]
            vmax = 2 * abs(similarity).max().item()
            plt.figure()
            plt.xticks([])
            plt.yticks([])
            plt.imshow(
                similarity.cpu().detach().numpy(),
                cmap="twilight",
                vmin=-vmax,
                vmax=vmax,
            )
            plt.savefig(
                f"{figure_prefix}-similarity-{weights_index}.png",
            )
            plt.close()
            plt.figure()
            plt.imshow(
                activations.cpu().detach().numpy(),
                cmap="twilight",
                vmin=-2 * abs(activations).max(),
                vmax=2 * abs(activations).max(),
            )
            plt.xticks([])
            plt.yticks([])
            plt.savefig(
                f"{figure_prefix}-activations-{weights_index}.png",
            )
            plt.close()
            reconstruction = functional.conv2d(
                activations.unsqueeze(0).unsqueeze(0),
                weights_kernel.unsqueeze(0).unsqueeze(0),
                padding="same",
            )[0, 0]
            vmax = 2 * abs(reconstruction).max().item()
            plt.figure()
            plt.imshow(
                reconstruction.cpu().detach().numpy(),
                cmap="twilight",
                vmin=-vmax,
                vmax=vmax,
            )
            plt.xticks([])
            plt.yticks([])
            plt.savefig(
                f"{figure_prefix}-reconstruction-{weights_index}.png",
            )
            plt.close()
        vmax = 2 * abs(reconstructed).max().item()
        plt.figure()
        plt.xticks([])
        plt.yticks([])
        plt.imshow(
            reconstructed[0, 0].cpu().detach().numpy(),
            cmap="twilight",
            vmin=-vmax,
            vmax=vmax,
        )
        plt.savefig(
            f"{figure_prefix}-reconstructed.png",
        )
        plt.close()


type _Batches = Iterable[tuple[torch.Tensor, torch.Tensor]]


@torch.no_grad()
def classifier_accuracy(
    model: nn.Module, loader: _Batches, device: torch.device
) -> float:
    """Count examples only from the requested split, including its final batch."""
    model.eval()
    correct = total = 0
    for data, labels in loader:
        predictions = model(data.to(device)).argmax(dim=1)
        correct += int((predictions == labels.to(device)).sum().item())
        total += len(predictions)
    return _accuracy(correct, total)


def fit_classifier(
    model: nn.Module,
    train: _Batches,
    validation: _Batches,
    device: torch.device,
    epochs: int,
) -> None:
    """Restore the weights from the epoch with highest validation accuracy."""
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    best_accuracy = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for data, labels in train:
            loss = functional.cross_entropy(model(data.to(device)), labels.to(device))
            optimizer.zero_grad()
            torch.autograd.backward(loss)
            optimizer.step()
        accuracy = classifier_accuracy(model, validation, device)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = deepcopy(model.state_dict())
    if best_state is None:
        msg = "No classifier checkpoint was selected"
        raise ValueError(msg)
    model.load_state_dict(best_state)


class _Scores(NamedTuple):
    """Mean reconstruction metrics and optional classifier accuracy."""

    flithos: float
    inverse_ratio: float
    loss: float
    accuracy: float | None


@torch.no_grad()
def evaluate_san(
    model: SAN1d | SAN2d,
    loader: _Batches,
    device: torch.device,
    classifier: nn.Module | None = None,
) -> _Scores:
    """Compute each example's compression and relative loss before averaging."""
    model.eval()
    if classifier is not None:
        classifier.eval()
    weights = sum(int(kernel.shape[0]) for kernel in model.weights_kernels)
    activation_cost = 1 + model.weights_kernels[0].ndim
    ratios = []
    losses = []
    correct = 0
    for batch, targets in loader:
        data = batch.to(device)
        activations: list[torch.Tensor] = []
        reconstructed = model(data, activations=activations)
        counts = torch.stack(activations, 1).flatten(1).count_nonzero(dim=1)
        ratios.extend(
            (weights + activation_cost * count) / data[0].numel()
            for count in counts.tolist()
        )
        error = (data - reconstructed).abs().flatten(1).mean(1)
        scale = data.abs().flatten(1).mean(1)
        losses.extend((error / scale).tolist())
        if classifier is not None:
            predictions = classifier(reconstructed).argmax(dim=1)
            correct += int((predictions == targets.to(device)).sum().item())
    if not ratios:
        msg = "Evaluation loader supplied no batches"
        raise ValueError(msg)
    return _Scores(
        float(np.hypot(ratios, losses).mean()),
        float(np.mean(ratios)),
        float(np.mean(losses)),
        _accuracy(correct, len(ratios)) if classifier is not None else None,
    )


def fit_san(
    model: SAN1d | SAN2d,
    train: _Batches,
    validation: _Batches,
    device: torch.device,
    epochs: int,
) -> list[float]:
    """Restore the lowest validation score's weights and return the training curve."""
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    scores = []
    best_score = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        for batch, _ in train:
            data = batch.to(device)
            loss = functional.l1_loss(data, model(data))
            optimizer.zero_grad()
            torch.autograd.backward(loss)
            optimizer.step()
        score = evaluate_san(model, validation, device).flithos
        scores.append(score)
        if score < best_score:
            best_score = score
            best_state = deepcopy(model.state_dict())
    if best_state is None:
        msg = "No finite validation score selected a SAN checkpoint"
        raise ValueError(msg)
    model.load_state_dict(best_state)
    return scores


type _Loader = DataLoader[tuple[torch.Tensor, int | torch.Tensor]]


def _classification_loaders(
    name: str, dataset_dir: Path, *, smoke: bool
) -> tuple[_Loader, _Loader, _Loader]:
    """Use the same train, validation and test splits for both classifiers."""
    if name == "UCI-epilepsy":
        training = _UCIEpilepsy("train")
        validation = _UCIEpilepsy("validation")
        testing = _UCIEpilepsy("test")
        train_range = range(10 if smoke else len(training))
        validation_range = range(10 if smoke else len(validation))
        test_range = range(10 if smoke else len(testing))
    else:
        if smoke:
            training = FakeData(
                60000, image_size=(1, 28, 28), num_classes=10, transform=ToTensor()
            )
            testing = FakeData(
                10000, image_size=(1, 28, 28), num_classes=10, transform=ToTensor()
            )
        else:
            dataset = MNIST if name == "MNIST" else FashionMNIST
            training = dataset(
                dataset_dir, download=True, train=True, transform=ToTensor()
            )
            testing = dataset(dataset_dir, train=False, transform=ToTensor())
        validation = training
        train_range = range(10 if smoke else 50000)
        validation_range = range(10, 20) if smoke else range(50000, 60000)
        test_range = range(10 if smoke else 10000)

    train: _Loader = DataLoader(
        training, batch_size=64, sampler=SubsetRandomSampler(train_range)
    )
    validate: _Loader = DataLoader(
        validation, batch_size=64, sampler=SubsetRandomSampler(validation_range)
    )
    test: _Loader = DataLoader(testing, sampler=SubsetRandomSampler(test_range))
    return train, validate, test


def _supervised_experiment(
    name: str, work_dir: Path, dataset_dir: Path, device: torch.device, *, smoke: bool
) -> float:
    """Compare classifiers on raw inputs and on frozen SAN reconstructions."""
    train, validate, test = _classification_loaders(name, dataset_dir, smoke=smoke)
    sample = test.dataset[0][0][0]
    epochs = 1 if smoke else 5
    if name == "UCI-epilepsy":
        classifier = partial(_CNN, 3)
        network = SAN1d
        activations = _SIGNAL_ACTIVATIONS
        sizes = range(8, 16)
        figure_size = 10
    else:
        classifier = partial(_FNN, 10, sample.shape)
        network = SAN2d
        activations = _IMAGE_ACTIVATIONS
        sizes = range(1, 7)
        figure_size = 4

    baseline = classifier().to(device)
    fit_classifier(baseline, train, validate, device, epochs)
    accuracy = classifier_accuracy(baseline, test, device)
    rows = []
    for size in sizes:
        row = []
        for kind, label in zip(activations, _ACTIVATION_NAMES, strict=True):
            layers = [
                _activation(kind, size, sample.shape[-1], border=2) for _ in range(2)
            ]
            san = network([size, size], layers).to(device)
            fit_san(san, train, validate, device, epochs)
            san.requires_grad_(requires_grad=False)
            head = classifier().to(device)
            fit_classifier(nn.Sequential(san, head), train, validate, device, epochs)
            scores = evaluate_san(san, test, device, head)
            if scores.accuracy is None:
                msg = "Missing classifier accuracy"
                raise ValueError(msg)
            row.extend(
                [
                    scores.inverse_ratio,
                    scores.loss,
                    scores.flithos,
                    scores.accuracy - accuracy,
                ]
            )
            if size == figure_size:
                slug = label.lower().replace(" ", "-")
                if isinstance(san, SAN1d):
                    _save_images_1d(sample, work_dir / name, san, slug, size)
                else:
                    _save_images_2d(sample, work_dir / name, san, slug)
        rows.append(row)

    headers = [
        "$CR^{-1}$",
        "$\\tilde{\\mathcal{L}}$",
        "$\\bar\\varphi$",
        "A\\textsubscript{$\\pm$\\%}",
    ]
    columns = pd.MultiIndex.from_product([_ACTIVATION_NAMES, headers])
    table = pd.DataFrame(rows, columns=columns, index=sizes)
    table.index.names = ["$m$"]
    table.style.format(
        precision=2,
        formatter=dict.fromkeys(columns[3::4], "{:.1f}"),
    ).to_latex(
        work_dir / f"table-{name.lower()}-supervised.tex",
        hrules=True,
        multicol_align="c",
    )
    return accuracy


def _generate_manuscript(work_dir: Path, dataset_dir: Path, *, smoke: bool) -> None:  # noqa: C901, PLR0915
    """Train SANs and compile the manuscript in this run's working directory."""
    plt.rcParams["font.size"] = 20
    plt.rcParams["image.interpolation"] = "none"
    plt.rcParams["savefig.bbox"] = "tight"
    if smoke:
        torch.set_num_threads(1)
        num_epochs_physionet = 1
        kernel_size_physionet_range = range(1, 10)
    else:
        num_epochs_physionet = 30
        kernel_size_physionet_range = range(1, 250)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_names = [
        "apnea-ecg",
        "bidmc",
        "bpssrat",
        "cebsdb",
        "ctu-uhb-ctgdb",
        "drivedb",
        "emgdb",
        "mitdb",
        "noneeg",
        "prcp",
        "shhpsgdb",
        "slpdb",
        "sufhsdb",
        "voiced",
        "wrist",
    ]
    xlim_weights = [74, 113, 10, 71, 45, 20, 9, 229, 37, 105, 15, 232, 40, 70, 173]
    sparse_activation_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][
        : len(_SIGNAL_ACTIVATIONS)
    ]
    results_physionet_rows = []
    shape = (len(_SIGNAL_ACTIVATIONS), len(dataset_names))
    flithos_mean_array = np.zeros((*shape, len(kernel_size_physionet_range)))
    validation_curves = np.zeros((*shape, num_epochs_physionet))
    gaussian_kde_input_array: npt.NDArray[np.float64] = np.zeros(
        (*flithos_mean_array.shape, 2)
    )
    for dataset_name_index, (dataset_name, xlim_weight) in enumerate(
        zip(dataset_names, xlim_weights, strict=True),
    ):
        results_physionet_row = []
        physionet_dataset_train = _PhysionetDataset(
            dataset_name, "train", dataset_dir=dataset_dir, smoke=smoke
        )
        dataloader_train = DataLoader(
            dataset=physionet_dataset_train,
            batch_size=2,
            shuffle=True,
        )
        physionet_dataset_validation = _PhysionetDataset(
            dataset_name, "validation", dataset_dir=dataset_dir, smoke=smoke
        )
        dataloader_validation = DataLoader(dataset=physionet_dataset_validation)
        physionet_dataset_test = _PhysionetDataset(
            dataset_name, "test", dataset_dir=dataset_dir, smoke=smoke
        )
        dataloader_test = DataLoader(dataset=physionet_dataset_test)
        fig, ax_main = plt.subplots(constrained_layout=True, figsize=(6, 6))
        for activation_index, (
            activation,
            sparse_activation_color,
            sparse_activation_name,
        ) in enumerate(
            zip(
                _SIGNAL_ACTIVATIONS,
                sparse_activation_colors,
                _ACTIVATION_NAMES,
                strict=True,
            )
        ):
            best_validation = float("inf")
            best = None
            for index, size in enumerate(kernel_size_physionet_range):
                layer = _activation(
                    activation, size, physionet_dataset_train.signal.shape[-1], border=3
                )
                model = SAN1d([size], [layer]).to(device)
                curve = fit_san(
                    model,
                    dataloader_train,
                    dataloader_validation,
                    device,
                    num_epochs_physionet,
                )
                scores = evaluate_san(model, dataloader_test, device)
                run = (activation_index, dataset_name_index, index)
                flithos_mean_array[run] = scores.flithos
                gaussian_kde_input_array[run] = (scores.loss, scores.inverse_ratio)
                ax_main.plot(
                    scores.loss,
                    scores.inverse_ratio,
                    "o",
                    c=sparse_activation_color,
                    markersize=3,
                )
                validation_score = min(curve)
                if validation_score < best_validation:
                    best_validation = validation_score
                    best = (size, model, scores)
                    validation_curves[activation_index, dataset_name_index] = curve
            if best is None:
                msg = "No kernel size produced a finite PhysioNet score"
                raise ValueError(msg)
            best_size, model_best, metrics = best
            results_physionet_row.extend(
                [best_size, metrics.inverse_ratio, metrics.loss, metrics.flithos]
            )
            _save_images_1d(
                physionet_dataset_test[0][0][0],
                work_dir / dataset_name,
                model_best,
                sparse_activation_name.lower().replace(" ", "-"),
                xlim_weight,
            )
            ax_main.arrow(
                metrics.loss,
                metrics.inverse_ratio,
                1.83 - metrics.loss,
                2.25 - 0.5 * activation_index - metrics.inverse_ratio,
            )
            fig.add_axes(
                (0.75, 0.81 - 0.165 * activation_index, 0.1, 0.1),
                facecolor="y",
            )
            plt.plot(
                model_best.weights_kernels[0].flip(0).cpu().detach().numpy().T,
                c=sparse_activation_color,
            )
            plt.xlim((0, xlim_weight))
            plt.xticks([])
            plt.yticks([])
        results_physionet_rows.append(results_physionet_row)
        plt.sca(ax_main)
        plt.xlim((0, 2.5))
        plt.ylim((0, 2.5))
        plt.xlabel("$\\tilde{\\mathcal{L}}$")
        plt.ylabel("$CR^{-1}$")
        plt.grid(visible=True)
        plt.title(dataset_name)
        plt.axhspan(2, 2.5, alpha=0.3, color="r")
        plt.axhspan(1, 2, alpha=0.3, color="orange")
        plt.axvspan(1, 2.5, alpha=0.3, color="gray")
        wedge = Wedge((0, 0), 1, theta1=0, theta2=90, alpha=0.3, color="g")
        ax_main.add_patch(wedge)
        plt.savefig(work_dir / f"{dataset_name}.png")
        plt.close()
    header = ["$m$", "$CR^{-1}$", "$\\tilde{\\mathcal{L}}$", "$\\bar\\varphi$"]
    columns = pd.MultiIndex.from_product([_ACTIVATION_NAMES, header])
    results_physionet_df = pd.DataFrame(
        results_physionet_rows,
        columns=columns,
        index=dataset_names,
    )
    results_physionet_df.index.names = ["Datasets"]
    styler = results_physionet_df.style
    styler.format(
        precision=2,
        formatter=dict.fromkeys(columns[::4], "{:.0f}"),
    )
    styler.to_latex(
        work_dir / "table-flithos-variable-kernel-size.tex",
        hrules=True,
        multicol_align="c",
    )
    for values, xlabel, legend_position, filename in (
        (
            validation_curves,
            "epochs",
            "lower left",
            "mean-flithos-validation-epochs.png",
        ),
        (
            flithos_mean_array,
            "$m$",
            "lower right",
            "mean-flithos-variable-kernel-size-list.png",
        ),
    ):
        fig, ax = plt.subplots(constrained_layout=True, figsize=(6, 6))
        handles = []
        x = range(1, values.shape[-1] + 1)
        for color, series in zip(sparse_activation_colors, values, strict=True):
            mu, sigma = series.mean(axis=0), series.std(axis=0)
            ax.fill_between(x, mu + sigma, mu - sigma, facecolor=color, alpha=0.3)
            line = ax.plot(x, mu, color=color)[0]
            band = ax.fill(np.nan, np.nan, color, alpha=0.3)[0]
            handles.append((band, line))
        ax.legend(handles, _ACTIVATION_NAMES, fontsize=12, loc=legend_position)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("$\\bar\\varphi$")
        ax.autoscale(enable=True, axis="x", tight=True)
        ax.set_ylim((0, 2.5))
        ax.grid(visible=True)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.savefig(work_dir / filename)
        plt.close(fig)
    fig = plt.figure(constrained_layout=True, figsize=(6, 6))
    fig_legend = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(range(2), range(2), range(2))
    non_sparse_model_description_patch = Patch(
        color="r",
        alpha=0.3,
        label="non-sparse model description",
    )
    worse_cr_than_original_data_patch = Patch(
        color="orange",
        alpha=0.3,
        label="worse $CR^{-1}$ than original data",
    )
    worse_l_than_constant_prediction_patch = Patch(
        color="gray",
        alpha=0.3,
        label="worse $\\tilde{\\mathcal{L}}$ than constant prediction",
    )
    varphi_less_than_one_patch = Patch(
        color="g",
        alpha=0.3,
        label="$\\bar\\varphi < 1$",
    )
    line2d_list = []
    for sparse_activation_name, sparse_activation_color in zip(
        _ACTIVATION_NAMES,
        sparse_activation_colors,
        strict=True,
    ):
        line2d_list.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label=sparse_activation_name,
                markerfacecolor=sparse_activation_color,
            ),
        )
    legend_handle_list = [
        non_sparse_model_description_patch,
        worse_cr_than_original_data_patch,
        worse_l_than_constant_prediction_patch,
        varphi_less_than_one_patch,
        *line2d_list,
    ]
    fig_legend.legend(handles=legend_handle_list, fontsize=22, loc="upper center")
    plt.savefig(work_dir / "legend.png")
    plt.close()
    fig, ax = plt.subplots(constrained_layout=True, figsize=(6, 6))
    gaussian_kde_input_array = gaussian_kde_input_array.reshape(
        gaussian_kde_input_array.shape[0],
        -1,
        2,
    )
    nbins = 200
    grid = np.linspace(0, 2.5, nbins)
    xi, yi = np.meshgrid(grid, grid)
    for sparse_activation_color, gaussian_kde_input_element_array in zip(
        sparse_activation_colors,
        gaussian_kde_input_array,
        strict=True,
    ):
        gkde = gaussian_kde(gaussian_kde_input_element_array.T)
        zi = gkde(np.vstack([xi.flatten(), yi.flatten()]))
        plt.contour(
            zi.reshape(xi.shape),
            [1, 999],
            colors=sparse_activation_color,
            extent=(0, 2.5, 0, 2.5),
        )
        plt.contourf(
            zi.reshape(xi.shape),
            [1, 999],
            colors=sparse_activation_color,
            extent=(0, 2.5, 0, 2.5),
        )
    plt.axhspan(2, 2.5, alpha=0.3, color="r")
    plt.axhspan(1, 2, alpha=0.3, color="orange")
    plt.axvspan(1, 2.5, alpha=0.3, color="gray")
    wedge = Wedge((0, 0), 1, theta1=0, theta2=90, alpha=0.3, color="g")
    ax.add_patch(wedge)
    plt.xlabel("$\\tilde{\\mathcal{L}}$")
    plt.ylabel("$CR^{-1}$")
    plt.xlim((0, 2.5))
    plt.ylim((0, 2.5))
    plt.grid(visible=True)
    plt.savefig(work_dir / "crrl-density-plot.png")
    plt.close()
    accuracies = {}
    for dataset_name in ("UCI-epilepsy", "MNIST", "FashionMNIST"):
        accuracies[f"{dataset_name.lower()}-supervised-accuracy"] = (
            _supervised_experiment(
                dataset_name, work_dir, dataset_dir, device, smoke=smoke
            )
        )
    pd.DataFrame(accuracies.items(), columns=["key", "value"]).to_csv(
        work_dir / "keys-values.csv", index=False, float_format="%.2f"
    )
    compile_pdf(_RESOURCE_PATH, work_dir)


def main(*, smoke: bool = False) -> None:
    """Publish the compiled paper to the package's artifact directory."""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RUNTIME_DIR) as directory:
        work_dir = Path(directory)
        _generate_manuscript(work_dir, RUNTIME_DIR / "datasets", smoke=smoke)
        (work_dir / "ms.pdf").replace(RUNTIME_DIR / "ms.pdf")


if __name__ == "__main__":
    main()
