"""
Reinforcement Learning Gridworld Toolkit
Python + NumPy implementation of core tabular RL algorithms from Sutton & Barto Ch. 3--8.

Included algorithm groups:
1. Dynamic Programming
   - Iterative Policy Evaluation
   - Policy Improvement
   - Policy Iteration
   - Value Iteration
2. Monte Carlo
   - First-Visit MC Prediction
   - Every-Visit MC Prediction
   - On-Policy MC Control with epsilon-soft policy
3. Temporal-Difference Learning
   - TD(0) Prediction
   - SARSA
   - Q-Learning
   - Expected SARSA
   - Double Q-Learning
4. n-step Bootstrapping
   - n-step TD Prediction
   - n-step SARSA
5. Planning
   - Dyna-Q
   - Prioritized Sweeping

The environment is intentionally small and readable so the algorithms are easy to compare.
"""

import heapq
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np


State = Tuple[int, int]
Action = str
Policy = Dict[State, Dict[Action, float]]
ValueFunction = Dict[State, float]
ActionValueFunction = Dict[State, Dict[Action, float]]


ACTIONS: Dict[Action, Tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

ACTION_LIST: List[Action] = list(ACTIONS.keys())


class Gridworld:
    """Small deterministic Gridworld environment for tabular RL experiments."""

    def __init__(self, rows: int, cols: int, terminals: List[State], step_reward: float = -1.0):
        self.rows = rows
        self.cols = cols
        self.terminals = set(terminals)
        self.step_reward = step_reward
        self.states: List[State] = [(r, c) for r in range(rows) for c in range(cols)]
        self.non_terminal_states: List[State] = [s for s in self.states if not self.is_terminal(s)]

    def is_terminal(self, state: State) -> bool:
        return state in self.terminals

    def actions(self, state: State) -> List[Action]:
        if self.is_terminal(state):
            return []
        return ACTION_LIST

    def next_state(self, state: State, action: Action) -> State:
        if self.is_terminal(state):
            return state

        row, col = state
        d_row, d_col = ACTIONS[action]
        new_row = row + d_row
        new_col = col + d_col

        if 0 <= new_row < self.rows and 0 <= new_col < self.cols:
            return new_row, new_col
        return state

    def reward(self, state: State, action: Action, next_state: State) -> float:
        if self.is_terminal(state):
            return 0.0
        return self.step_reward

    def step(self, state: State, action: Action) -> Tuple[State, float, bool]:
        next_s = self.next_state(state, action)
        r = self.reward(state, action, next_s)
        done = self.is_terminal(next_s)
        return next_s, r, done

    def random_start_state(self) -> State:
        return random.choice(self.non_terminal_states)


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def zero_values(env: Gridworld) -> ValueFunction:
    return {state: 0.0 for state in env.states}


def zero_action_values(env: Gridworld) -> ActionValueFunction:
    return {state: {action: 0.0 for action in env.actions(state)} for state in env.states}


def make_random_policy(env: Gridworld) -> Policy:
    policy: Policy = {}
    for state in env.states:
        actions = env.actions(state)
        if not actions:
            policy[state] = {}
        else:
            prob = 1.0 / len(actions)
            policy[state] = {action: prob for action in actions}
    return policy


def make_greedy_policy(env: Gridworld, Q: ActionValueFunction) -> Policy:
    policy: Policy = {}
    for state in env.states:
        actions = env.actions(state)
        if not actions:
            policy[state] = {}
            continue

        best_action = max(actions, key=lambda a: Q[state][a])
        policy[state] = {action: 0.0 for action in actions}
        policy[state][best_action] = 1.0
    return policy


def epsilon_greedy_action(env: Gridworld, Q: ActionValueFunction, state: State, epsilon: float) -> Action:
    actions = env.actions(state)
    if random.random() < epsilon:
        return random.choice(actions)
    return max(actions, key=lambda a: Q[state][a])


def epsilon_greedy_probs(env: Gridworld, Q: ActionValueFunction, state: State, epsilon: float) -> Dict[Action, float]:
    actions = env.actions(state)
    if not actions:
        return {}

    n = len(actions)
    best_action = max(actions, key=lambda a: Q[state][a])
    probs = {action: epsilon / n for action in actions}
    probs[best_action] += 1.0 - epsilon
    return probs


def choose_from_policy(policy: Policy, state: State) -> Action:
    actions = list(policy[state].keys())
    probs = list(policy[state].values())
    return random.choices(actions, weights=probs, k=1)[0]


def generate_episode(env: Gridworld, policy: Policy, max_steps: int = 100) -> List[Tuple[State, Action, float]]:
    state = env.random_start_state()
    episode: List[Tuple[State, Action, float]] = []

    for _ in range(max_steps):
        if env.is_terminal(state):
            break

        action = choose_from_policy(policy, state)
        next_s, reward, done = env.step(state, action)
        episode.append((state, action, reward))
        state = next_s

        if done:
            break

    return episode


def action_value(env: Gridworld, V: ValueFunction, state: State, action: Action, gamma: float) -> float:
    next_s, reward, _ = env.step(state, action)
    return reward + gamma * V[next_s]


def print_values(V: ValueFunction, rows: int, cols: int) -> None:
    for r in range(rows):
        row = []
        for c in range(cols):
            row.append(f"{V[(r, c)]:6.2f}")
        print(" ".join(row))


def print_policy(policy: Policy, rows: int, cols: int) -> None:
    for r in range(rows):
        row = []
        for c in range(cols):
            state = (r, c)
            if not policy[state]:
                row.append("  T  ")
            else:
                best_action = max(policy[state], key=policy[state].get)
                row.append(f"  {best_action}  ")
        print(" ".join(row))


# -----------------------------------------------------------------------------
# 1. Dynamic Programming Algorithms
# -----------------------------------------------------------------------------

def iterative_policy_evaluation(env: Gridworld, policy: Policy, gamma: float = 1.0, theta: float = 1e-6) -> ValueFunction:
    """Evaluate a fixed policy using the Bellman expectation backup."""
    V = zero_values(env)

    while True:
        delta = 0.0
        new_V = V.copy()

        for state in env.states:
            if env.is_terminal(state):
                new_V[state] = 0.0
                continue

            expected_value = 0.0
            for action, prob in policy[state].items():
                expected_value += prob * action_value(env, V, state, action, gamma)

            delta = max(delta, abs(expected_value - V[state]))
            new_V[state] = expected_value

        V = new_V
        if delta < theta:
            break

    return V


def policy_improvement(env: Gridworld, V: ValueFunction, gamma: float = 1.0) -> Policy:
    """Improve a policy by acting greedily with respect to a value function."""
    policy: Policy = {}

    for state in env.states:
        actions = env.actions(state)
        if not actions:
            policy[state] = {}
            continue

        values = {action: action_value(env, V, state, action, gamma) for action in actions}
        best_action = max(values, key=values.get)
        policy[state] = {action: 0.0 for action in actions}
        policy[state][best_action] = 1.0

    return policy


def policy_iteration(env: Gridworld, gamma: float = 1.0, theta: float = 1e-6) -> Tuple[ValueFunction, Policy]:
    """Alternate policy evaluation and policy improvement until stable."""
    policy = make_random_policy(env)

    while True:
        old_policy = policy
        V = iterative_policy_evaluation(env, policy, gamma, theta)
        policy = policy_improvement(env, V, gamma)

        if policy == old_policy:
            return V, policy


def value_iteration(env: Gridworld, gamma: float = 1.0, theta: float = 1e-6) -> Tuple[ValueFunction, Policy]:
    """Compute the optimal value function using Bellman optimality backups."""
    V = zero_values(env)

    while True:
        delta = 0.0
        new_V = V.copy()

        for state in env.states:
            actions = env.actions(state)
            if not actions:
                new_V[state] = 0.0
                continue

            best_value = max(action_value(env, V, state, action, gamma) for action in actions)
            delta = max(delta, abs(best_value - V[state]))
            new_V[state] = best_value

        V = new_V
        if delta < theta:
            break

    policy = policy_improvement(env, V, gamma)
    return V, policy


# -----------------------------------------------------------------------------
# 2. Monte Carlo Algorithms
# -----------------------------------------------------------------------------

def first_visit_mc_prediction(env: Gridworld, policy: Policy, episodes: int, gamma: float = 1.0) -> ValueFunction:
    """Estimate V(s) by averaging returns after the first visit to each state."""
    V = zero_values(env)
    returns: Dict[State, List[float]] = {state: [] for state in env.states}

    for _ in range(episodes):
        episode = generate_episode(env, policy)
        G = 0.0
        visited_states = set()

        for t in reversed(range(len(episode))):
            state, _, reward = episode[t]
            G = reward + gamma * G

            if state not in visited_states:
                visited_states.add(state)
                returns[state].append(G)
                V[state] = float(np.mean(returns[state]))

    return V


def every_visit_mc_prediction(env: Gridworld, policy: Policy, episodes: int, gamma: float = 1.0) -> ValueFunction:
    """Estimate V(s) by averaging returns after every visit to each state."""
    V = zero_values(env)
    returns: Dict[State, List[float]] = {state: [] for state in env.states}

    for _ in range(episodes):
        episode = generate_episode(env, policy)
        G = 0.0

        for t in reversed(range(len(episode))):
            state, _, reward = episode[t]
            G = reward + gamma * G
            returns[state].append(G)
            V[state] = float(np.mean(returns[state]))

    return V


def mc_control_epsilon_soft(env: Gridworld, episodes: int, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """On-policy Monte Carlo control using epsilon-soft action selection."""
    Q = zero_action_values(env)
    returns: Dict[Tuple[State, Action], List[float]] = defaultdict(list)

    for _ in range(episodes):
        policy = {state: epsilon_greedy_probs(env, Q, state, epsilon) for state in env.states}
        episode = generate_episode(env, policy)

        G = 0.0
        visited_pairs = set()

        for t in reversed(range(len(episode))):
            state, action, reward = episode[t]
            G = reward + gamma * G

            if (state, action) not in visited_pairs:
                visited_pairs.add((state, action))
                returns[(state, action)].append(G)
                Q[state][action] = float(np.mean(returns[(state, action)]))

    final_policy = {state: epsilon_greedy_probs(env, Q, state, epsilon) for state in env.states}
    return Q, final_policy


# -----------------------------------------------------------------------------
# 3. Temporal-Difference Algorithms
# -----------------------------------------------------------------------------

def td_zero_prediction(env: Gridworld, policy: Policy, episodes: int, alpha: float = 0.1, gamma: float = 1.0) -> ValueFunction:
    """TD(0) policy evaluation using one-step bootstrapping."""
    V = zero_values(env)

    for _ in range(episodes):
        state = env.random_start_state()

        while not env.is_terminal(state):
            action = choose_from_policy(policy, state)
            next_s, reward, done = env.step(state, action)

            target = reward + gamma * V[next_s]
            V[state] += alpha * (target - V[state])

            state = next_s
            if done:
                break

    return V


def sarsa(env: Gridworld, episodes: int, alpha: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """On-policy TD control."""
    Q = zero_action_values(env)

    for _ in range(episodes):
        state = env.random_start_state()
        action = epsilon_greedy_action(env, Q, state, epsilon)

        while not env.is_terminal(state):
            next_s, reward, done = env.step(state, action)

            if done:
                target = reward
                Q[state][action] += alpha * (target - Q[state][action])
                break

            next_action = epsilon_greedy_action(env, Q, next_s, epsilon)
            target = reward + gamma * Q[next_s][next_action]
            Q[state][action] += alpha * (target - Q[state][action])

            state = next_s
            action = next_action

    return Q, make_greedy_policy(env, Q)


def q_learning(env: Gridworld, episodes: int, alpha: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """Off-policy TD control using the greedy next-state action in the target."""
    Q = zero_action_values(env)

    for _ in range(episodes):
        state = env.random_start_state()

        while not env.is_terminal(state):
            action = epsilon_greedy_action(env, Q, state, epsilon)
            next_s, reward, done = env.step(state, action)

            if done:
                target = reward
            else:
                best_next = max(Q[next_s].values())
                target = reward + gamma * best_next

            Q[state][action] += alpha * (target - Q[state][action])
            state = next_s

    return Q, make_greedy_policy(env, Q)


def expected_sarsa(env: Gridworld, episodes: int, alpha: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """Expected SARSA uses the expected next Q-value under the epsilon-greedy policy."""
    Q = zero_action_values(env)

    for _ in range(episodes):
        state = env.random_start_state()

        while not env.is_terminal(state):
            action = epsilon_greedy_action(env, Q, state, epsilon)
            next_s, reward, done = env.step(state, action)

            if done:
                target = reward
            else:
                probs = epsilon_greedy_probs(env, Q, next_s, epsilon)
                expected_next = sum(probs[a] * Q[next_s][a] for a in probs)
                target = reward + gamma * expected_next

            Q[state][action] += alpha * (target - Q[state][action])
            state = next_s

    return Q, make_greedy_policy(env, Q)


def double_q_learning(env: Gridworld, episodes: int, alpha: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """Double Q-learning reduces maximization bias by splitting value estimates."""
    Q1 = zero_action_values(env)
    Q2 = zero_action_values(env)

    def combined_Q() -> ActionValueFunction:
        return {
            state: {action: Q1[state][action] + Q2[state][action] for action in env.actions(state)}
            for state in env.states
        }

    for _ in range(episodes):
        state = env.random_start_state()

        while not env.is_terminal(state):
            Qsum = combined_Q()
            action = epsilon_greedy_action(env, Qsum, state, epsilon)
            next_s, reward, done = env.step(state, action)

            if random.random() < 0.5:
                if done:
                    target = reward
                else:
                    best_next = max(env.actions(next_s), key=lambda a: Q1[next_s][a])
                    target = reward + gamma * Q2[next_s][best_next]
                Q1[state][action] += alpha * (target - Q1[state][action])
            else:
                if done:
                    target = reward
                else:
                    best_next = max(env.actions(next_s), key=lambda a: Q2[next_s][a])
                    target = reward + gamma * Q1[next_s][best_next]
                Q2[state][action] += alpha * (target - Q2[state][action])

            state = next_s

    Q = combined_Q()
    return Q, make_greedy_policy(env, Q)


# -----------------------------------------------------------------------------
# 4. n-step Bootstrapping Algorithms
# -----------------------------------------------------------------------------

def n_step_td_prediction(env: Gridworld, policy: Policy, episodes: int, n: int = 3, alpha: float = 0.1, gamma: float = 1.0) -> ValueFunction:
    """n-step TD prediction, bridging one-step TD and Monte Carlo."""
    V = zero_values(env)

    for _ in range(episodes):
        states = [env.random_start_state()]
        rewards = [0.0]
        T = float("inf")
        t = 0

        while True:
            if t < T:
                state = states[t]
                action = choose_from_policy(policy, state)
                next_s, reward, done = env.step(state, action)
                rewards.append(reward)
                states.append(next_s)
                if done:
                    T = t + 1

            tau = t - n + 1
            if tau >= 0:
                G = 0.0
                upper = tau + n if T == float("inf") else min(tau + n, int(T))

                for i in range(tau + 1, upper + 1):
                    G += (gamma ** (i - tau - 1)) * rewards[i]

                if tau + n < T:
                    G += (gamma ** n) * V[states[tau + n]]

                V[states[tau]] += alpha * (G - V[states[tau]])

            if tau == T - 1:
                break
            t += 1

    return V


def n_step_sarsa(env: Gridworld, episodes: int, n: int = 3, alpha: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """n-step SARSA control."""
    Q = zero_action_values(env)

    for _ in range(episodes):
        states = [env.random_start_state()]
        actions = [epsilon_greedy_action(env, Q, states[0], epsilon)]
        rewards = [0.0]
        T = float("inf")
        t = 0

        while True:
            if t < T:
                next_s, reward, done = env.step(states[t], actions[t])
                rewards.append(reward)
                states.append(next_s)

                if done:
                    T = t + 1
                else:
                    actions.append(epsilon_greedy_action(env, Q, next_s, epsilon))

            tau = t - n + 1
            if tau >= 0:
                G = 0.0
                upper = tau + n if T == float("inf") else min(tau + n, int(T))

                for i in range(tau + 1, upper + 1):
                    G += (gamma ** (i - tau - 1)) * rewards[i]

                if tau + n < T:
                    G += (gamma ** n) * Q[states[tau + n]][actions[tau + n]]

                s_tau = states[tau]
                a_tau = actions[tau]
                Q[s_tau][a_tau] += alpha * (G - Q[s_tau][a_tau])

            if tau == T - 1:
                break
            t += 1

    return Q, make_greedy_policy(env, Q)


# -----------------------------------------------------------------------------
# 5. Planning Algorithms
# -----------------------------------------------------------------------------

def dyna_q(env: Gridworld, episodes: int, planning_steps: int = 10, alpha: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """Dyna-Q combines direct RL updates with simulated planning updates from a learned model."""
    Q = zero_action_values(env)
    model: Dict[Tuple[State, Action], Tuple[State, float]] = {}

    for _ in range(episodes):
        state = env.random_start_state()

        while not env.is_terminal(state):
            action = epsilon_greedy_action(env, Q, state, epsilon)
            next_s, reward, done = env.step(state, action)

            if done:
                target = reward
            else:
                target = reward + gamma * max(Q[next_s].values())
            Q[state][action] += alpha * (target - Q[state][action])

            model[(state, action)] = (next_s, reward)

            for _ in range(planning_steps):
                sim_state, sim_action = random.choice(list(model.keys()))
                sim_next, sim_reward = model[(sim_state, sim_action)]

                if env.is_terminal(sim_next):
                    sim_target = sim_reward
                else:
                    sim_target = sim_reward + gamma * max(Q[sim_next].values())
                Q[sim_state][sim_action] += alpha * (sim_target - Q[sim_state][sim_action])

            state = next_s

    return Q, make_greedy_policy(env, Q)


def predecessors(env: Gridworld) -> Dict[State, List[Tuple[State, Action]]]:
    """Map each state to all state-action pairs that can transition into it."""
    pred: Dict[State, List[Tuple[State, Action]]] = {state: [] for state in env.states}

    for state in env.states:
        for action in env.actions(state):
            next_s, _, _ = env.step(state, action)
            pred[next_s].append((state, action))

    return pred


def prioritized_sweeping(env: Gridworld, episodes: int, planning_steps: int = 10, priority_threshold: float = 1e-4, alpha: float = 0.1, gamma: float = 1.0, epsilon: float = 0.1) -> Tuple[ActionValueFunction, Policy]:
    """Prioritized sweeping focuses planning updates on state-action pairs with large expected changes."""
    Q = zero_action_values(env)
    model: Dict[Tuple[State, Action], Tuple[State, float]] = {}
    pred = predecessors(env)
    queue: List[Tuple[float, Tuple[State, Action]]] = []

    def priority(state: State, action: Action, next_s: State, reward: float) -> float:
        if env.is_terminal(next_s):
            target = reward
        else:
            target = reward + gamma * max(Q[next_s].values())
        return abs(target - Q[state][action])

    for _ in range(episodes):
        state = env.random_start_state()

        while not env.is_terminal(state):
            action = epsilon_greedy_action(env, Q, state, epsilon)
            next_s, reward, done = env.step(state, action)
            model[(state, action)] = (next_s, reward)

            p = priority(state, action, next_s, reward)
            if p > priority_threshold:
                heapq.heappush(queue, (-p, (state, action)))

            for _ in range(planning_steps):
                if not queue:
                    break

                _, (s, a) = heapq.heappop(queue)
                s_next, r = model[(s, a)]

                if env.is_terminal(s_next):
                    target = r
                else:
                    target = r + gamma * max(Q[s_next].values())
                Q[s][a] += alpha * (target - Q[s][a])

                for p_state, p_action in pred[s]:
                    if (p_state, p_action) not in model:
                        continue
                    p_next, p_reward = model[(p_state, p_action)]
                    p_val = priority(p_state, p_action, p_next, p_reward)
                    if p_val > priority_threshold:
                        heapq.heappush(queue, (-p_val, (p_state, p_action)))

            state = next_s
            if done:
                break

    return Q, make_greedy_policy(env, Q)


# -----------------------------------------------------------------------------
# Demo runner
# -----------------------------------------------------------------------------

def run_demo() -> None:
    env = Gridworld(
        rows=4,
        cols=4,
        terminals=[(0, 0), (3, 3)],
        step_reward=-1.0,
    )

    gamma = 1.0
    theta = 1e-6

    print("\n=== Value Iteration ===")
    V_vi, pi_vi = value_iteration(env, gamma=gamma, theta=theta)
    print_values(V_vi, env.rows, env.cols)
    print("Policy:")
    print_policy(pi_vi, env.rows, env.cols)

    print("\n=== Policy Iteration ===")
    V_pi, pi_pi = policy_iteration(env, gamma=gamma, theta=theta)
    print_values(V_pi, env.rows, env.cols)
    print("Policy:")
    print_policy(pi_pi, env.rows, env.cols)

    print("\n=== First-Visit Monte Carlo Prediction on Optimal Policy ===")
    V_mc = first_visit_mc_prediction(env, pi_vi, episodes=5000, gamma=gamma)
    print_values(V_mc, env.rows, env.cols)

    print("\n=== TD(0) Prediction on Optimal Policy ===")
    V_td = td_zero_prediction(env, pi_vi, episodes=5000, alpha=0.1, gamma=gamma)
    print_values(V_td, env.rows, env.cols)

    print("\n=== Q-Learning ===")
    Q_q, pi_q = q_learning(env, episodes=5000, alpha=0.1, gamma=gamma, epsilon=0.1)
    print_policy(pi_q, env.rows, env.cols)

    print("\n=== SARSA ===")
    Q_sarsa, pi_sarsa = sarsa(env, episodes=5000, alpha=0.1, gamma=gamma, epsilon=0.1)
    print_policy(pi_sarsa, env.rows, env.cols)

    print("\n=== Expected SARSA ===")
    Q_exp, pi_exp = expected_sarsa(env, episodes=5000, alpha=0.1, gamma=gamma, epsilon=0.1)
    print_policy(pi_exp, env.rows, env.cols)

    print("\n=== n-step SARSA ===")
    Q_n, pi_n = n_step_sarsa(env, episodes=5000, n=3, alpha=0.1, gamma=gamma, epsilon=0.1)
    print_policy(pi_n, env.rows, env.cols)

    print("\n=== Dyna-Q ===")
    Q_dyna, pi_dyna = dyna_q(env, episodes=1000, planning_steps=10, alpha=0.1, gamma=gamma, epsilon=0.1)
    print_policy(pi_dyna, env.rows, env.cols)

    print("\n=== Prioritized Sweeping ===")
    Q_ps, pi_ps = prioritized_sweeping(env, episodes=1000, planning_steps=10, alpha=0.1, gamma=gamma, epsilon=0.1)
    print_policy(pi_ps, env.rows, env.cols)


if __name__ == "__main__":
    random.seed(1)
    np.random.seed(1)
    run_demo()
