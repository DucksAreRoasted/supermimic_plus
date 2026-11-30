from supermimic.learners.imagined_critic import ImaginedCriticLearner
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from tests.test_policy_learner import _ConstantCritic, _DummyActor, _TwoStepEnv


def test_two_value_steps_reuse_one_rollout():
  from unittest.mock import patch

  env = _TwoStepEnv()
  learner = ImaginedCriticLearner(
    _DummyActor(),
    _ConstantCritic(1.0),
    env,
    ActorCriticPolicyLearnerCfg(horizon=2),
    critic_epochs=2,
  )
  optimizer = learner.critic_optimizers[0]
  with (
    patch.object(env, "reset", wraps=env.reset) as reset,
    patch.object(optimizer, "step", wraps=optimizer.step) as step,
  ):
    learner.update()
  assert reset.call_count == 1
  assert step.call_count == 2
