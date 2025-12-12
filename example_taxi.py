import gym
import time

env = gym.make("Taxi-v3", render_mode="human")

for _ in range(4):
    env.reset()
    time.sleep(2)
