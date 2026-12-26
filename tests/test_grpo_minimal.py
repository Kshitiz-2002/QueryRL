"""The numbers here were worked out by hand; see the comments."""

import math

import pytest
import torch

from grpo_minimal import completion_mask, group_advantages, grpo_loss, main


def test_advantages_by_hand():
    # Group 1: rewards 1, 0. Mean 0.5, sample std sqrt((0.25 + 0.25) / 1) = 0.70711.
    # Advantage = 0.5 / 0.70711 = 0.70711. Group 2: all equal, so 0.
    a = group_advantages(torch.tensor([1.0, 0.0, 0.1, 0.1]), group_size=2, eps=0.0 + 1e-12)
    assert a.tolist() == pytest.approx([0.70711, -0.70711, 0.0, 0.0], abs=1e-4)


def test_groups_do_not_mix():
    # The easy question's group is not rewarded for being easy.
    a = group_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]), group_size=2)
    assert a.abs().max() == 0


def test_loss_by_hand():
    # Ratios 1.5 and 0.5, clip 0.2.
    # A = +1, ratio 1.5: min(1.5, 1.2) = 1.2   -> loss -1.2  (gain is capped)
    # A = +1, ratio 0.5: min(0.5, 0.8) = 0.5   -> loss -0.5
    # A = -2, ratio 1.5: min(-3.0, -2.4) = -3  -> loss  3.0  (no cap when it got worse)
    # A = -2, ratio 0.5: masked out.
    # Completion 1: (-1.2 - 0.5) / 2 = -0.85. Completion 2: 3.0 / 1. Mean: 2.15 / 2 = 1.075
    new = torch.log(torch.tensor([[1.5, 0.5], [1.5, 0.5]]))
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    loss = grpo_loss(new, torch.zeros(2, 2), torch.tensor([1.0, -2.0]), mask)
    assert loss.item() == pytest.approx(1.075, abs=1e-5)


def test_gradient_is_policy_gradient_when_ratio_is_one():
    # d/dx of -A * exp(x - old) at x = old is -A.
    new = torch.tensor([[math.log(0.5)]], requires_grad=True)
    grpo_loss(new, new.detach(), torch.tensor([0.7]), torch.ones(1, 1)).backward()
    assert new.grad.item() == pytest.approx(-0.7)


def test_mask_keeps_the_end_token():
    assert completion_mask(torch.tensor([[3, 10, 4], [10, 10, 1], [1, 2, 3]])).tolist() == [
        [1, 1, 0], [1, 0, 0], [1, 1, 1]]


def test_reward_goes_up():
    history = main(steps=120)
    assert sum(history[-10:]) / 10 > sum(history[:10]) / 10 + 0.3
