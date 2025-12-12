import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


def update_q(Q, s, a, r, s_next, alpha, gamma):
    target = r + gamma * np.max(Q[s_next])
    Q[s, a] += alpha * (target - Q[s, a])
    return Q


def epsilon_greedy(Q, s, epsilon):
    if np.random.rand() < epsilon:
        return np.random.randint(Q.shape[1])
    return np.argmax(Q[s])


if __name__ == "__main__":
    env = gym.make("Taxi-v3", render_mode="human")
    Q = np.zeros((env.observation_space.n, env.action_space.n))

    alpha = 0.1
    gamma = 0.95
    epsilon = 0.2

    n_epochs = 200
    max_steps = 100
    rewards = []

    for e in range(n_epochs):
        total_reward = 0
        s, _ = env.reset()

        for _ in range(max_steps):
            a = epsilon_greedy(Q, s, epsilon)
            s_next, r, done, _, _ = env.step(a)
            Q = update_q(Q, s, a, r, s_next, alpha, gamma)
            s = s_next
            total_reward += r
            if done:
                break

        rewards.append(total_reward)
        print("Episode", e + 1, ": Reward =", total_reward)

    print("Average reward over all episodes:", np.mean(rewards))
    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Q-Learning: Taxi-v3")
    plt.grid(True)
    plt.show()

    env.close()
