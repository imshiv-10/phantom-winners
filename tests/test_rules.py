import torch

from phantom_winners.rules import bas_grpo, dr_grpo

REWARDS = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])


def test_dr_grpo_is_the_centred_reward():
    expected = torch.tensor([[0.5, 0.5, -0.5, -0.5], [0.75, -0.25, -0.25, -0.25]])
    assert torch.equal(dr_grpo(REWARDS), expected)


def test_bas_grpo_has_the_same_total_size():
    assert torch.isclose(bas_grpo(REWARDS).abs().sum(), dr_grpo(REWARDS).abs().sum())


def test_bas_grpo_is_softer_on_wrong_answers():
    coefficients = bas_grpo(REWARDS)[0]
    share = coefficients[2:].abs().sum() / coefficients.abs().sum()
    assert 0.32 < share < 0.34  # the paper reports 33%, against 50% for Dr.GRPO


def test_no_correct_answer_means_no_update():
    assert not bas_grpo(torch.zeros(2, 4)).any()
    assert not dr_grpo(torch.zeros(2, 4)).any()
