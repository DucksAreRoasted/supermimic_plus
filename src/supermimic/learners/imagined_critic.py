"""Single-rollout G1 actor update with full-batch imagined value regression."""

import torch

from supermimic.learners.learner_utils import _optimize_step
from supermimic.learners.policy_learner import ActorCriticPolicyLearner, gae_returns


class ImaginedCriticLearner(ActorCriticPolicyLearner):
  def __init__(self, *args, critic_epochs, **kwargs):
    if critic_epochs < 1:
      raise ValueError("critic_epochs must be positive")
    super().__init__(*args, **kwargs)
    self.critic_epochs = critic_epochs
    self._actor_updates = 0

  def _fit_critic(self, rollout, last_obs):
    steps = torch.stack(rollout)
    with torch.no_grad():
      targets = (
        gae_returns(
          self.critic(steps["critic"]),
          self.critic(last_obs["critic"]),
          steps["reward"].unsqueeze(-1),
          steps["done"].unsqueeze(-1),
          self.cfg.gamma,
          self.cfg.lam,
        )
        .clamp(max=self._v_max)
        .flatten(0, 1)
      )
    inputs = steps["critic"].flatten(0, 1)
    self.critic.requires_grad_(True)
    for _ in range(self.critic_epochs):
      loss = torch.nn.functional.mse_loss(self.critic(inputs), targets)
      _optimize_step(
        self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
      )
    self._actor_updates += 1
    return {"value_function": loss.detach()}
