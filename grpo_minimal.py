"""One GRPO step by hand, in plain PyTorch, on a tiny model. For learning only.

The task: given a start digit, write 6 digits. The reward is the share of digits that equal
the start digit. The real training uses TRL, but the maths is the same:

  1. sample G completions per prompt from the current model
  2. score every completion
  3. advantage = (reward - group mean) / group std       <- this replaces PPO's value network
  4. loss = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A), averaged over the tokens of
     each completion, then over completions (as TRL does)
  5. update

Run: python grpo_minimal.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 11  # digits 0-9 and an end token
END = 10
LENGTH = 6


class TinyModel(nn.Module):
    """One causal attention block. Input (B, T) token ids, output (B, T, VOCAB) logits."""

    def __init__(self, dim=32):
        super().__init__()
        self.token = nn.Embedding(VOCAB, dim)
        self.position = nn.Embedding(LENGTH + 1, dim)
        self.block = nn.TransformerEncoderLayer(
            dim, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=True
        )
        self.head = nn.Linear(dim, VOCAB)

    def forward(self, ids):
        t = ids.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(t)
        x = self.token(ids) + self.position(torch.arange(t))
        return self.head(self.block(x, src_mask=mask, is_causal=True))


@torch.no_grad()
def sample(model, prompts):
    """Append LENGTH sampled tokens to each prompt. prompts: (B, 1)."""
    ids = prompts
    for _ in range(LENGTH):
        probs = F.softmax(model(ids)[:, -1], dim=-1)
        ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
    return ids


def completion_mask(completions):
    """1 for every token up to and including the first END, 0 after it."""
    ended_before = (completions == END).cumsum(dim=1) - (completions == END).int()
    return (ended_before == 0).float()


def reward(prompts, completions, mask):
    """Share of the LENGTH positions that repeat the start digit before END."""
    return ((completions == prompts) * mask).sum(dim=1) / LENGTH


def token_logprobs(model, ids):
    """log p(token) for each completion token. Position t predicts token t + 1."""
    logprobs = F.log_softmax(model(ids[:, :-1]), dim=-1)
    return logprobs.gather(2, ids[:, 1:].unsqueeze(2)).squeeze(2)


def group_advantages(rewards, group_size, eps=1e-4):
    """Compare each completion only with the others for the same prompt.

    If every completion in a group gets the same reward, all advantages are 0 and the
    group teaches the model nothing.
    """
    groups = rewards.view(-1, group_size)
    mean, std = groups.mean(dim=1, keepdim=True), groups.std(dim=1, keepdim=True)
    return ((groups - mean) / (std + eps)).view(-1)


def grpo_loss(new_logprobs, old_logprobs, advantages, mask, clip=0.2):
    """The clipped loss, the same shape as in PPO. One advantage is shared by all its tokens."""
    ratio = torch.exp(new_logprobs - old_logprobs)
    a = advantages.unsqueeze(1)
    per_token = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    per_completion = (per_token * mask).sum(dim=1) / mask.sum(dim=1)
    return per_completion.mean()  # every completion counts the same, long or short


def grpo_step(model, optimizer, questions, group_size=8, epochs=2):
    """Returns the mean reward of the sampled completions, before the update."""
    prompts = questions.repeat_interleave(group_size, dim=0)  # q0 q0 ... q1 q1 ...
    ids = sample(model, prompts)
    completions = ids[:, 1:]
    mask = completion_mask(completions)
    rewards = reward(prompts, completions, mask)
    advantages = group_advantages(rewards, group_size)
    with torch.no_grad():
        old_logprobs = token_logprobs(model, ids)  # frozen: the policy that did the sampling

    # In the first epoch the ratio is exactly 1, so clipping only matters from the second on.
    for _ in range(epochs):
        loss = grpo_loss(token_logprobs(model, ids), old_logprobs, advantages, mask)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return rewards.mean().item()


def main(steps=200):
    torch.manual_seed(0)
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    history = []
    for step in range(steps):
        questions = torch.randint(0, 10, (8, 1))
        history.append(grpo_step(model, optimizer, questions))
        if step % 20 == 0 or step == steps - 1:
            print(f"step {step:3d}  mean reward {history[-1]:.3f}")
    return history


if __name__ == "__main__":
    main()
