"""PPO with the paper's block-level reward-prediction auxiliary loss (Sec. 3.2).

The per-MB task reward computed inside the env (e.g. per-block detection
precision) is exposed through ``info["block_reward"]``. A VecEnv wrapper
(:class:`BlockRewardVecWrapper`) records the latest map per env; a custom
rollout buffer (:class:`BlockRewardDictRolloutBuffer`) stores one map per
transition; :class:`AuxPPO` adds ``0.1 * MSE`` between a reward head on the
shared 64-dim latent and the true per-block reward map to the PPO loss.

Uses ordinary MSE, coefficient 0.1 (paper Appendix 7.7). Block assignment and
empty-block targets remain declared reproduction choices (see README).
"""
import time
import numpy as np
import torch as th
from torch import nn
import torch.nn.functional as F

from stable_baselines3 import PPO
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.common.vec_env.base_vec_env import VecEnvWrapper


def gradient_diagnostics(losses, shared_parameters, actor_parameters):
    """Frozen pre-clip first-minibatch pressure, not a convergence conclusion.

    autograd.grad leaves .grad and optimizer state untouched. Only diagnostics;
    the usual backward/clip/step below still executes the unmodified PPO loss.
    """
    parameters=list(shared_parameters)+list(actor_parameters)
    n_shared=sum(p.numel() for p in shared_parameters);vectors={};metrics={}
    for name,loss in losses.items():
        gradients=th.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
        vector=th.cat([(th.zeros_like(p) if g is None else g).detach().flatten()
                       for p,g in zip(parameters,gradients)])
        vectors[name]=vector[:n_shared]
        metrics[name+"_shared_norm"]=float(vector[:n_shared].norm())
        metrics[name+"_actor_norm"]=float(vector[n_shared:].norm())
    for name in ("weighted_value","weighted_auxiliary"):
        metrics[name+"_shared_cosine_with_policy"]=float(F.cosine_similarity(
            vectors[name],vectors["policy"],dim=0))
    return metrics


class BlockRewardVecWrapper(VecEnvWrapper):
    """Captures ``info['block_reward']`` of the most recent step per env."""

    def __init__(self, venv, mb_shape):
        super().__init__(venv)
        self.mb_shape = mb_shape
        self.last_block_reward = np.zeros((self.num_envs, *mb_shape),
                                          dtype=np.float32)
        self.last_block_mask = np.zeros((self.num_envs, *mb_shape),
                                        dtype=np.float32)

    def reset(self):
        self.last_block_reward[:] = 0.0
        self.last_block_mask[:] = 0.0
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        for i, info in enumerate(infos):
            br = info.get("block_reward")
            if br is not None:
                self.last_block_reward[i] = br
                # Mask: blocks that contain at least one prediction (or any
                # non-zero label). Empty blocks get near-zero aux weight.
                self.last_block_mask[i] = (np.abs(br) > 1e-8).astype(np.float32)
        return obs, rewards, dones, infos


class BlockRewardDictRolloutBuffer(DictRolloutBuffer):
    """DictRolloutBuffer that also stores the per-MB reward map + mask."""

    def __init__(self, *args, mb_shape=(20, 30), **kwargs):
        self.mb_shape = mb_shape
        super().__init__(*args, **kwargs)

    def reset(self):
        self.block_rewards = np.zeros(
            (self.buffer_size, self.n_envs, *self.mb_shape), dtype=np.float32)
        self.block_masks = np.zeros(
            (self.buffer_size, self.n_envs, *self.mb_shape), dtype=np.float32)
        super().reset()

    def add(self, obs, action, reward, episode_start, value, log_prob,
            block_reward=None, block_mask=None):
        if block_reward is not None:
            self.block_rewards[self.pos] = block_reward
        if block_mask is not None:
            self.block_masks[self.pos] = block_mask
        super().add(obs, action, reward, episode_start, value, log_prob)

    def get(self, batch_size=None):
        """Yield ``(samples, block_rewards, block_masks)``."""
        assert self.full, ""
        indices = np.random.permutation(self.buffer_size * self.n_envs)
        if not self.generator_ready:
            for key, obs in self.observations.items():
                self.observations[key] = self.swap_and_flatten(obs)
            _tensor_names = ["actions", "values", "log_probs",
                             "advantages", "returns",
                             "block_rewards", "block_masks"]
            for tensor in _tensor_names:
                self.__dict__[tensor] = self.swap_and_flatten(
                    self.__dict__[tensor])
            self.generator_ready = True

        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            batch_inds = indices[start_idx:start_idx + batch_size]
            samples = self._get_samples(batch_inds)
            br = self.to_torch(
                self.block_rewards[batch_inds].reshape(len(batch_inds), -1))
            bm = self.to_torch(
                self.block_masks[batch_inds].reshape(len(batch_inds), -1))
            yield samples, br, bm
            start_idx += batch_size


class AuxPPO(PPO):
    """PPO + aux_loss_coef * masked MSE(reward_head(latent), per-block rewards)."""

    def __init__(self, *args, aux_loss_coef=0.1, mb_shape=(20, 30),
                 aux_empty_weight=1.0, **kwargs):
        if aux_empty_weight != 1.0:
            raise ValueError("Paper-aligned objective requires unweighted MSE")
        kwargs.setdefault("rollout_buffer_class",
                          BlockRewardDictRolloutBuffer)
        kwargs.setdefault("rollout_buffer_kwargs", dict(mb_shape=mb_shape))
        self.aux_loss_coef = aux_loss_coef
        self.aux_empty_weight = float(aux_empty_weight)
        self._aux_mb_shape = mb_shape
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        n = self._aux_mb_shape[0] * self._aux_mb_shape[1]
        self.policy.reward_head = nn.Sequential(
            nn.Linear(self.policy.features_dim, 128), nn.ReLU(),
            nn.Linear(128, n),
        ).to(self.device)
        self.policy.optimizer.add_param_group(
            {"params": self.policy.reward_head.parameters()})

    def collect_rollouts(self, env, callback, rollout_buffer,
                         n_rollout_steps):
        if getattr(self, "session_deadline", float("inf")) <= time.monotonic(): return False
        if getattr(self, "paper_iterations", 0) >= getattr(self, "session_stop_iteration", float("inf")): return False
        orig_add = rollout_buffer.add
        get_br = getattr(env, "last_block_reward", None)
        get_bm = getattr(env, "last_block_mask", None)

        def add_with_br(obs, action, reward, episode_start, value, log_prob):
            br = get_br.copy() if isinstance(get_br, np.ndarray) else None
            bm = get_bm.copy() if isinstance(get_bm, np.ndarray) else None
            orig_add(obs, action, reward, episode_start, value, log_prob,
                     block_reward=br, block_mask=bm)

        rollout_buffer.add = add_with_br
        try:
            return super().collect_rollouts(env, callback, rollout_buffer,
                                            n_rollout_steps)
        finally:
            rollout_buffer.add = orig_add

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["on_update", "session_deadline", "session_stop_iteration"]

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)

        entropy_losses, pg_losses, value_losses, aux_losses = [], [], [], []
        clip_fractions = []
        continue_training = True
        measured_gradients = False

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data, block_rewards, block_masks in \
                    self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions)
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss = -th.min(
                    advantages * ratio,
                    advantages * th.clamp(ratio, 1 - clip_range,
                                          1 + clip_range),
                ).mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(
                    th.mean((th.abs(ratio - 1) > clip_range).float()).item())

                value_loss = F.mse_loss(rollout_data.returns, values)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                # --- auxiliary block-reward prediction (paper Sec. 3.2) ---
                latent = self.policy.extract_features(
                    rollout_data.observations)
                pred = self.policy.reward_head(latent)
                aux_loss = F.mse_loss(pred, block_rewards)
                aux_losses.append(aux_loss.item())

                loss = (policy_loss + self.ent_coef * entropy_loss
                        + self.vf_coef * value_loss
                        + self.aux_loss_coef * aux_loss)

                if not measured_gradients:
                    actor_params = (list(self.policy.mlp_extractor.policy_net.parameters())
                                    + list(self.policy.action_net.parameters()))
                    diagnostics=gradient_diagnostics(
                        {"policy":policy_loss,"weighted_value":self.vf_coef*value_loss,
                         "weighted_auxiliary":self.aux_loss_coef*aux_loss},
                        list(self.policy.features_extractor.parameters()),
                        actor_params)
                    for key,value in diagnostics.items():self.logger.record("gradient/"+key,value)
                    latent_det = latent.detach()
                    self.logger.record("train/latent_tanh_sat_frac",float((latent_det.abs()>0.99).float().mean()))
                    self.logger.record("train/latent_std",float(latent_det.std(dim=0).mean()) if latent_det.shape[0]>1 else 0.0)
                    self.logger.record("train/aux_target_nonzero_fraction",float((block_rewards!=0).float().mean()))
                    self.logger.record("train/aux_prediction_abs_mean",float(pred.detach().abs().mean()))
                    measured_gradients = True

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean(
                        (th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and \
                        approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to "
                              f"reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(),
                                            self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(),
            self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/aux_reward_loss", np.mean(aux_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record(
                "train/std", th.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates,
                           exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)


        self.paper_iterations = getattr(self, "paper_iterations", 0) + 1
        if getattr(self, "on_update", None) is not None: self.on_update(self)
