"""Learned Belief Semantic LDBA Wrapper.

Tracks task progress using a learned recurrent state estimator:
    h_{t+1}, logits_t = estimator.step(h_t, y_t, u_{t-1}, q^hard_t)
    q_pred = argmax(logits_t)

Features fed to policy:
- Embedding of q_pred (guaranteed valid LDBA state embedding)
- Epsilon embeddings of q_pred
- Epsilon mask corresponding to q_pred

Scoring, rewards, sink detection, and termination strictly use ground-truth `ldba_state`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from experiments.belief_semltl.learned_tracker import LearnedStateEstimator
from jaxolotl.alg.curriculum.wrapper import CurriculumResetOptions
from jaxolotl.alg.sem_ltl.wrappers.noisy_semantic_ldba_wrapper import (
    _resolve_true_epsilon_successor,
    corrupt_assignment,
)
from jaxolotl.alg.sem_ltl.wrappers.semantic_ldba_wrapper import SemanticLDBAObservation
from jaxolotl.environments.environment import Environment, EnvObservation, EnvTransition
from jaxolotl.environments.wrappers import EnvWrapper
from jaxolotl.environments.wrappers.wrapper import WrapperState
from jaxolotl.ltl.automata.jax_semantic_ldba import JaxSemanticLDBA


class LearnedBeliefWrapperState[TObsFeatures: NamedTuple](WrapperState):
    ldba: JaxSemanticLDBA
    ldba_state: jax.Array            # Ground-truth state (evaluator, termination, reward)
    perceived_ldba_state: jax.Array  # Deterministic noisy monitor state (hard)
    estimator_hidden: jax.Array      # GRU hidden state (hidden_dim,)
    pred_ldba_state: jax.Array       # Output state from learned estimator (fed to policy)
    obs: EnvObservation[TObsFeatures]
    propositions: jax.Array
    perceived_propositions: jax.Array
    has_disagreed: jax.Array
    prev_action: jax.Array           # scalar int32 (0..4)


class LearnedBeliefSemanticLDBAWrapper[
    TEnvParams,
    TObsFeatures: NamedTuple,
](EnvWrapper[TEnvParams, TObsFeatures, CurriculumResetOptions]):
    estimator: LearnedStateEstimator
    noise_prob: jax.Array
    overwrite_finite: bool

    def __init__(
        self,
        env: (
            EnvWrapper[TEnvParams, TObsFeatures, CurriculumResetOptions]
            | Environment[Any, Any, TEnvParams, TObsFeatures, CurriculumResetOptions]
        ),
        estimator: LearnedStateEstimator,
        noise_prob: float | jax.Array = 0.0,
        overwrite_finite: bool = True,
    ):
        super().__init__(env)
        self.estimator = estimator
        self.noise_prob = jnp.array(noise_prob, dtype=jnp.float32)
        self.overwrite_finite = overwrite_finite

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: LearnedBeliefWrapperState | None,
        params: TEnvParams,
        options: CurriculumResetOptions | None = None,
    ) -> tuple[LearnedBeliefWrapperState, SemanticLDBAObservation[TObsFeatures]]:
        assert options is not None, "CurriculumResetOptions must be provided."
        re_state, obs = super().reset(key, state, params, options)
        propositions = self._env.compute_propositions(re_state, params)
        true_assignment = self._env.map_assignment_to_index(propositions)

        noise_key = jax.random.fold_in(key, 0)
        perceived_assignment = corrupt_assignment(
            noise_key,
            true_assignment,
            len(self._env.assignments()),
            self.noise_prob,
        )
        perceived_propositions = self._env.assignments_array[perceived_assignment]
        initial_state = options.task.initial_state

        h0 = self.estimator.initial_hidden()
        init_prev_action = jnp.array(4, dtype=jnp.int32)  # start token

        # Initial step through estimator
        h1, logits = self.estimator.step(
            h0, perceived_assignment, init_prev_action, initial_state
        )
        # At step 0, initial state is known a priori
        pred_state = initial_state

        state = LearnedBeliefWrapperState(
            state=re_state,
            ldba=options.task,
            ldba_state=initial_state,
            perceived_ldba_state=initial_state,
            estimator_hidden=h1,
            pred_ldba_state=pred_state,
            obs=obs,
            propositions=propositions,
            perceived_propositions=perceived_propositions,
            has_disagreed=jnp.array(False, dtype=jnp.bool_),
            prev_action=init_prev_action,
        )

        embedding = state.ldba.get_embedding(state.pred_ldba_state)
        eps_embeddings = state.ldba.get_epsilon_embeddings(state.pred_ldba_state)
        epsilon_enabled = self._epsilon_enabled(
            state.ldba, state.pred_ldba_state, perceived_assignment
        )
        return state, SemanticLDBAObservation.from_obs(
            obs, embedding, eps_embeddings, epsilon_enabled
        )

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: LearnedBeliefWrapperState,
        action: jax.Array,
        params: TEnvParams,
    ) -> EnvTransition[LearnedBeliefWrapperState, TObsFeatures]:
        # Handle epsilon vs physical action
        regular_action, execute_epsilon, epsilon_idx = self._parse_action(action)
        sub_key, noise_key = jax.random.split(key)

        transition = self._env.step(sub_key, state.state, regular_action, params)
        propositions = self._env.compute_propositions(transition.state, params)
        true_assignment = self._env.map_assignment_to_index(propositions)

        perceived_assignment = corrupt_assignment(
            noise_key,
            true_assignment,
            len(self._env.assignments()),
            self.noise_prob,
        )
        perceived_propositions = self._env.assignments_array[perceived_assignment]

        # 1. Update true automaton state
        true_reg = state.ldba.step(state.ldba_state, true_assignment)
        true_eps = state.ldba.step_epsilon(state.ldba_state, epsilon_idx)
        next_true_state = _resolve_true_epsilon_successor(
            current_true_state=state.ldba_state,
            regular_successor=true_reg,
            epsilon_successor=true_eps,
            execute_epsilon=execute_epsilon,
        )

        # 2. Update perceived deterministic (hard) automaton state
        hard_reg = state.ldba.step(state.perceived_ldba_state, perceived_assignment)
        hard_eps = state.ldba.step_epsilon(state.perceived_ldba_state, epsilon_idx)
        next_hard_state = jnp.where(execute_epsilon, hard_eps, hard_reg)

        # 3. Step the learned state estimator
        # prev_action is physical action regular_action (0..3)
        next_hidden, logits = self.estimator.step(
            state.estimator_hidden,
            perceived_assignment,
            regular_action,
            next_hard_state,
        )
        # Select argmax state prediction
        next_pred_state = jnp.argmax(logits)

        # Check disagreement for logging: does pred state match true state?
        disagreed_this_step = next_pred_state != next_true_state
        has_disagreed = state.has_disagreed | disagreed_this_step

        next_state = LearnedBeliefWrapperState(
            state=transition.state,
            ldba=state.ldba,
            ldba_state=next_true_state,
            perceived_ldba_state=next_hard_state,
            estimator_hidden=next_hidden,
            pred_ldba_state=next_pred_state,
            obs=transition.observation,
            propositions=propositions,
            perceived_propositions=perceived_propositions,
            has_disagreed=has_disagreed,
            prev_action=regular_action,
        )

        # Build policy observation
        embedding = next_state.ldba.get_embedding(next_state.pred_ldba_state)
        eps_embeddings = next_state.ldba.get_epsilon_embeddings(next_state.pred_ldba_state)
        epsilon_enabled = self._epsilon_enabled(
            next_state.ldba, next_state.pred_ldba_state, perceived_assignment
        )
        observation = SemanticLDBAObservation.from_obs(
            transition.observation, embedding, eps_embeddings, epsilon_enabled
        )

        # Reward and termination from ground truth
        is_accepting = next_state.ldba.is_accepting(next_state.ldba_state)
        is_sink = next_state.ldba.is_sink(next_state.ldba_state)
        done = transition.done | is_accepting | is_sink

        reward = jnp.where(is_accepting, 1.0, 0.0)
        reward = jnp.where(is_sink, -1.0, reward)

        info = dict(transition.info)
        info["is_sink"] = is_sink
        info["disagreement"] = has_disagreed
        info["hard_state"] = next_hard_state
        info["pred_state"] = next_pred_state
        info["true_state"] = next_true_state

        return EnvTransition(
            state=next_state,
            observation=observation,
            reward=reward,
            done=done,
            info=info,
            propositions=perceived_propositions,
        )

    def _parse_action(self, action: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Convert scalar composite action to regular action, epsilon flag, and epsilon index."""
        # LetterWorld has 4 physical actions: 0, 1, 2, 3
        # Actions >= 4 are epsilon transitions: epsilon_idx = action - 4
        is_epsilon = action >= 4
        regular_action = jnp.where(is_epsilon, 0, action)
        epsilon_idx = jnp.where(is_epsilon, action - 4, 0)
        return regular_action, is_epsilon, epsilon_idx

    def _epsilon_enabled(
        self, ldba: JaxSemanticLDBA, state: jax.Array, assignment: jax.Array
    ) -> jax.Array:
        # Compute epsilon availability for current state
        # eps_trans shape: (max_states, max_eps)
        has_eps = ldba.eps_transitions[state] != -1
        return has_eps
