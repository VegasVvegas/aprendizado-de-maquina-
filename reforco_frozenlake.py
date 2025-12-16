import gym
import numpy as np

env = gym.make("FrozenLake-v1", is_slippery=True)

q_table = np.zeros((env.observation_space.n, env.action_space.n))

alpha = 0.8
gamma = 0.95
episodios = 5000

for e in range(episodios):
    estado = env.reset()[0]
    done = False

    while not done:
        acao = np.argmax(q_table[estado] + np.random.randn(1, env.action_space.n)*(1/(e+1)))
        novo_estado, recompensa, done, _, _ = env.step(acao)

        q_table[estado, acao] = q_table[estado, acao] + alpha * (
            recompensa + gamma * np.max(q_table[novo_estado]) - q_table[estado, acao]
        )

        estado = novo_estado

print("Treinamento concluído!")
print("Q-Table final:")
print(q_table)