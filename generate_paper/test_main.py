# Copyright (c) 2026- Paschalis Bizopoulos
"""Check sparse activations, validation checkpoints and the generated manuscript."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from manuscript import check_pdf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import generate_paper

if TYPE_CHECKING:
    import pytest


_EXPECTED_MS_PDF_SHA256 = (
    "efafead89833e898692fb2eff9ba6ec1f1808e30dae80360d0c22cc2619b536f"
)


def test_manuscript_pdf_should_match_the_expected_sha256_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate the manuscript and compare its bytes with the pinned baseline."""
    output = tmp_path / generate_paper.RUNTIME_DIR.relative_to(Path.home())
    monkeypatch.setattr(generate_paper, "RUNTIME_DIR", output)
    repository = "sparsely-activated-networks"
    pdf = tmp_path / "github.com/pbizopoulos" / repository / "generate_paper/tmp/ms.pdf"
    check_pdf(
        lambda: generate_paper.main(smoke=True),
        tmp_path,
        pdf,
        _EXPECTED_MS_PDF_SHA256,
        only=True,
    )


def test_pooling_should_keep_the_signed_peak_in_each_image_window() -> None:
    """Each channel has four independent windows, including negative peaks."""
    image = torch.tensor(
        [
            [1.0, -4.0, 7.0, 2.0],
            [2.0, 3.0, 1.0, 0.0],
            [0.0, 1.0, 3.0, 2.0],
            [-5.0, 2.0, 1.0, 6.0],
        ]
    )
    expected = torch.tensor(
        [
            [0.0, -4.0, 7.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [-5.0, 0.0, 0.0, 6.0],
        ]
    )
    pooled = generate_paper.ExtremaPoolIndices2D(2)(torch.stack([image, -image])[None])
    torch.testing.assert_close(pooled, torch.stack([expected, -expected])[None])


def test_classifier_should_restore_the_best_epoch_and_score_test_examples_only() -> (
    None
):
    """Training crosses the validation decision boundary in the second epoch."""
    device = torch.device("cpu")
    model = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.03], [0.0]]))
    train = DataLoader(TensorDataset(torch.ones(1, 1), torch.tensor([1])))
    validation = DataLoader(TensorDataset(torch.ones(1, 1), torch.tensor([0])))
    test = DataLoader(
        TensorDataset(torch.ones(3, 1), torch.tensor([1, 1, 0])), batch_size=2
    )
    generate_paper.fit_classifier(model, train, validation, device, epochs=2)
    torch.testing.assert_close(
        generate_paper.classifier_accuracy(model, test, device), 100 / 3
    )


def test_san_should_restore_the_lowest_validation_loss_before_testing() -> None:
    """The first step reconstructs exactly, then optimizer momentum overshoots."""
    device = torch.device("cpu")
    model = generate_paper.SAN1d([1], [nn.Identity()])
    with torch.no_grad():
        model.weights_kernels[0].fill_(0.99)
    data = torch.tensor([[[1.0, 0.0]], [[1.0, 1.0]]])
    loader = DataLoader(TensorDataset(data, torch.tensor([0, 0])), batch_size=2)
    first, second = generate_paper.fit_san(model, loader, loader, device, epochs=2)
    if first >= second:
        msg = "Expected the first epoch to give the better validation score"
        raise AssertionError(msg)
    scores = generate_paper.evaluate_san(model, loader, device)
    torch.testing.assert_close(scores.loss, 0.0)
    torch.testing.assert_close(scores.inverse_ratio, 2.0)
