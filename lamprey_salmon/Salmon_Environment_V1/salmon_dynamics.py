import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def estuary_dynamics(E, b, q, h, P):
    # ChatGPT recommendation on avoiding division by zero errors
    EPS = 1e-9
    E = np.maximum(E, EPS)     
    a = b * E**q               
    denom = 1 + np.sum(a*h*E)  
    denom = max(denom, EPS)     
    F_hat = (a * E) / denom
    return E - F_hat * P

def river_dynamics(R, alpha, K, noise_mean=1, noise_sd=0.01):
    beta = alpha / K
    random_noise = np.random.normal(noise_mean, noise_sd)
    return R * (alpha / (1 + beta * R)) * random_noise

def ocean_dynamics(J, s_o, D):
    E = np.zeros(2)
    if J[0] != 0:
        E[0] = J[0] * s_o * (1 - np.e**(-D[0] / max(J[1], 1e-6)))
    E[1] = J[1] * s_o * (1 - np.e**(-D[1] * J[0]))
    return E

def dynamics(R, params):
    b, q, h, P, alpha, K, s_o, D = params["b"], params["q"], params["h"], params["P"], params["alpha"], params["K"], params["s_o"], params["D"]
    
    P = np.random.lognormal(mean=np.log(10000), sigma=0.3)
    s_o = np.random.lognormal(mean=np.log(0.0602), sigma=0.2)
    
    river_pop = river_dynamics(R, alpha, K)
    if np.isnan(river_pop).any():
        print(f"Estuary Pop: {R}")
        print(f"River Pop: {river_pop}")
        print(f"Alpha: {alpha[1]}")
    ocean_pop = ocean_dynamics(river_pop, s_o, D)
    if np.isnan(ocean_pop).any():
        print(f"Estuary Pop: {R}")
        print(f"River Pop: {river_pop}")
        print(f"Ocean Pop: {ocean_pop}")
        print(f"Alpha: {alpha[1]}")
    estuary_pop = estuary_dynamics(ocean_pop, b, q, h, P)
    if np.isnan(estuary_pop).any():
        print(f"Estuary Pop: {R}")
        print(f"River Pop: {river_pop}")
        print(f"Ocean Pop: {ocean_pop}")
        print(f"Estuary Pop Final: {estuary_pop}")
        print(f"Alpha: {alpha[1]}")
    
    return estuary_pop

def simulate_dynamics(action_func, env):
    T=env.Tmax
    timestep_pops = np.zeros((T, len(env.initial_pop)))
    timestep_pops[0] = env.initial_pop
    rewards = []
    actions = []
    obs_S = []
    obs_L = []
                    
    for i in range(1, T):
        obs = env.observe(env.state)
        action = action_func(obs)
        actions.append(action)
        observation, reward, terminated, done, info = env.step(action)
        obs_S.append(observation[0])
        obs_L.append(observation[1])
        timestep_pops[i] = env.population_units(observation)
        rewards.append(reward)
    
    t = np.arange(1, T)
    print(f"Salmon Pop Mean: {np.mean(timestep_pops[1:, 0])}")
    print(f"Lamprey Pop Mean: {np.mean(timestep_pops[1:, 1])}")
    y_S = np.log(timestep_pops[1:, 0])
    y_L = np.log(timestep_pops[1:, 1])
    
    plt.figure()
    plt.plot(t, y_S, label="Salmon")
    plt.plot(t, y_L, label="Lamprey")
    plt.legend()
    plt.xlabel("Time")
    plt.ylabel("Population")
    plt.title("Salmon vs Lamprey Population Simulation")
    # plt.xlim(1, T)
    plt.ylim(9, 13)
    plt.show()

    plt.figure()
    plt.plot(t, rewards, label="Rewards")
    plt.legend()
    plt.xlabel("Time")
    plt.ylabel("Reward")
    plt.title("Rewards Over Time Simulation")
    plt.show()

    plt.figure()
    plt.plot(t, actions, label="Actions")
    plt.legend()
    plt.xlabel("Time")
    plt.ylabel("Actions")
    plt.title("Actions Over Time Simulation")
    plt.show()

    plt.figure()
    plt.scatter(obs_S, obs_L, c=actions, cmap="coolwarm", alpha=0.7) # ChatGPT recommendation on 3 variable plot
    plt.xlabel("Salmon Population")
    plt.ylabel("Lamprey Population")
    plt.colorbar(label="Action")
    plt.title("Observations vs Actions")
    plt.show()