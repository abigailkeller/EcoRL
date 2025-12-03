import numpy as np
import gymnasium as gym

from salmon_dynamics import dynamics as dyn

class SalmonEnv(gym.Env):
    """A 3-species ecosystem model with two control actions"""
    parameters = {
    "s_o" : 0.0602,
    "P" : 10000,
    "D" : np.array([7e6, 5e-5]),
    "K" : np.array([3e6, 3e6]),
    "alpha" : np.array([225, 225]),
    "b" : np.array([np.e**(2.25), np.e**(2.042)]),
    "h" : np.array([0.2049, 0.1447]),
    "q" : -0.6031,
    }
    
    def __init__(self, config=None):
        config = config or {}

        ## these parameters may be specified in config
        self.Tmax = config.get("Tmax", 3200)
        self.initial_pop = config.get("initial_pop", 0.5 * SalmonEnv.parameters["K"])
        self.parameters = config.get("parameters", SalmonEnv.parameters)
        self.dynamics = config.get("dynamics", dyn)
        self.observe = config.get("observe", lambda state: state) # default to perfectly observed case
        self.bound = 2 * self.parameters["K"]

        self.action_space = gym.spaces.Box(
            np.array([-1], dtype=np.float32),
            np.array([1], dtype=np.float32),
            dtype = np.float32
        )
        self.observation_space = gym.spaces.Box(
            np.array([-1, -1], dtype=np.float32),
            np.array([1, 1], dtype=np.float32),
            dtype=np.float32,
        )
        self.reset(seed=config.get("seed", None))


    def reset(self, *, seed=None, options=None):
        self.timestep = 0
        self.initial_pop = 0.5 * np.array([3e6, 3e6])
        self.state = self.state_units(self.initial_pop)
        info = {}
        return self.observe(self.state), info


    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        pop = self.population_units(self.state) # current state in natural units
        self.perform_action(action)

        nextpop = self.dynamics(pop, self.parameters)

        self.timestep += 1
        terminated = bool(self.timestep > self.Tmax)

        self.state = self.state_units(nextpop) # transform into [-1, 1] space
        observation = self.observe(self.state) # same as self.state
        
        epsilon = 1e-9
        reward = self.calculate_reward(nextpop)
        truncated = False
        info = {}

        if np.isnan(observation).any():
            print(f"Action: {action}")
            print("⚠️ NaN in observation after step!", observation, pop, nextpop)
        if np.isnan(reward):
            print(f"Action: {action}")
            print("⚠️ NaN reward detected!", observation, pop, nextpop)
        
        return observation, reward, terminated, truncated, info

    def state_units(self, pop):
        self.state = 2 * pop / self.bound - 1
        self.state = np.clip(self.state,
                             np.repeat(-1, self.state.__len__()),
                             np.repeat(1, self.state.__len__()))
        return np.float32(self.state)

    def population_units(self, state):
        pop = (state + 1) * self.bound /2
        return np.clip(pop,
                       np.repeat(0, pop.__len__()),
                       np.repeat(np.inf, pop.__len__()))
    
    def perform_action(self, action):
        a = float(action[0])  # ensure scalar

        alpha_min = 125
        alpha_max = 225
    
        # map action [-1,1] to alpha range
        new_alpha = alpha_min + (a + 1) * (alpha_max - alpha_min) / 2

        # assign updated alpha
        self.parameters["alpha"][1] = new_alpha

    def calculate_reward(self, nextpop):
        # [0, 1.3*3e6] --> [0, 1]
        return (nextpop[0] / self.bound[0])