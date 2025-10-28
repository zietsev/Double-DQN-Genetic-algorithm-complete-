# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import random
# import pickle
# import matplotlib.pyplot as plt
# from collections import deque
# import pygame
# import gym
# from gym import spaces
# import torch.nn.functional as F
# import time
# import csv
# import os
# from datetime import datetime

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")

# # ==================== 1. Environment ====================
# class MultiAgentGridEnv(gym.Env):
#     metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
    
#     def __init__(self, size=15, render_mode=None):
#         self.size = size
#         self.render_mode = render_mode
#         self.window_size = 720
#         self.window = None
#         self.clock = None
        
#         # Agents start at corners
#         self.start_positions = [
#             np.array([0, 0]),          # UAV 1: Top-left
#             np.array([size-1, 0]),     # UAV 2: Top-right
#             np.array([0, size-1]),     # UAV 3: Bottom-left
#             np.array([size-1, size-1]) # UAV 4: Bottom-right
#         ]
        
#         # Action space (4 UAVs, 4 actions each)
#         self.action_space = spaces.Tuple([spaces.Discrete(4) for _ in range(4)])
        
#         # Observation space (7-channel grid)
#         self.observation_space = spaces.Tuple([
#             spaces.Box(low=0, high=1, shape=(7, size, size), dtype=np.float32)
#             for _ in range(4)
#         ])
        
#         # Movement directions
#         self._action_to_direction = {
#             0: np.array([1, 0]),   # Right
#             1: np.array([0, 1]),    # Down
#             2: np.array([-1, 0]),   # Left
#             3: np.array([0, -1])    # Up
#         }
        
#         # Initialize environment
#         self._generate_static_elements()
#         self.reset()

#     def _generate_static_elements(self):
#         """Create obstacles, victims, and wind zones"""
#         # 10% obstacles (avoid corners)
#         self.obstacle_map = np.zeros((self.size, self.size))
#         num_obstacles = int(0.10 * self.size ** 2)
#         placed = 0
#         while placed < num_obstacles:
#             x, y = np.random.randint(0, self.size, 2)
#             if (x, y) not in [(p[0], p[1]) for p in self.start_positions] and self.obstacle_map[y, x] == 0:
#                 self.obstacle_map[y, x] = 1
#                 placed += 1

#         # 8% victims
#         self.victim_map = np.zeros((self.size, self.size))
#         num_victims = int(0.08 * self.size ** 2)
#         placed = 0
#         while placed < num_victims:
#             x, y = np.random.randint(0, self.size, 2)
#             if self.obstacle_map[y, x] == 0 and self.victim_map[y, x] == 0:
#                 self.victim_map[y, x] = 1
#                 placed += 1
#         self.total_victims = num_victims

#         # 10% wind zones
#         self.wind_map = {}
#         num_wind = int(0.10 * self.size ** 2)
#         directions = list(self._action_to_direction.values())
#         placed = 0
#         while placed < num_wind:
#             x, y = np.random.randint(0, self.size, 2)
#             if (x, y) not in self.wind_map and self.obstacle_map[y, x] == 0:
#                 self.wind_map[(x, y)] = {
#                     "dir": directions[np.random.choice(4)],
#                     "speed": np.random.uniform(0.2, 1.0)
#                 }
#                 placed += 1

#     def reset(self):
#         """Reset environment state"""
#         self.agent_positions = [pos.copy() for pos in self.start_positions]
#         self.coverage_maps = [np.zeros((self.size, self.size)) for _ in range(4)]
#         self.victim_found_maps = [np.zeros((self.size, self.size)) for _ in range(4)]
#         self.battery_maps = [np.full((self.size, self.size), -1) for _ in range(4)]
#         self.batteries = [1.0 for _ in range(4)]  # Full battery
#         self.step_count = 0
#         self.victims_found = [0 for _ in range(4)]
        
#         if self.render_mode == "human":
#             self._render_frame()
            
#         return tuple([self._get_obs_for(i) for i in range(4)])

#     def _get_obs_for(self, agent_id):
#         """Create 7-channel observation for one agent"""
#         agent_pos = self.agent_positions[agent_id]
#         obs = np.zeros((7, self.size, self.size))
        
#         # Channel 0: Agent position
#         obs[0, agent_pos[1], agent_pos[0]] = 1
        
#         # Channel 1: Coverage map
#         obs[1] = self.coverage_maps[agent_id]
        
#         # Channel 2: Victim map (undiscovered)
#         obs[2] = self.victim_map * (1 - self.victim_found_maps[agent_id])
        
#         # Channel 3: Risk map
#         obs[3] = np.random.uniform(0, 0.5, (self.size, self.size))
        
#         # Channel 4: Obstacle map
#         obs[4] = self.obstacle_map
        
#         # Channel 5: Battery map
#         obs[5] = np.clip(self.battery_maps[agent_id], 0, 1)
        
#         # Channel 6: Time map (normalized)
#         obs[6] = np.full((self.size, self.size), self.step_count / 1000)
        
#         return obs

#     def step(self, actions):
#         """Execute one environment step"""
#         rewards = [0]*4
#         terminated = [False]*4
#         truncated = [False]*4
        
#         for i in range(4):
#             if self.batteries[i] <= 0:
#                 terminated[i] = True
#                 continue
                
#             # Movement with wind effect
#             pos = self.agent_positions[i]
#             move = self._action_to_direction[actions[i]]
            
#             # Apply wind if in wind zone
#             wind = self.wind_map.get(tuple(pos), {"dir": np.array([0,0]), "speed":0})
#             move = move + wind["dir"] * wind["speed"] * 0.5
            
#             next_pos = pos + np.round(move).astype(int)
            
#             # Boundary and obstacle check
#             if (np.any(next_pos < 0) or np.any(next_pos >= self.size) or 
#                 self.obstacle_map[next_pos[1], next_pos[0]] == 1):
#                 next_pos = pos
#                 rewards[i] -= 0.1  # Collision penalty
                
#             # Update position
#             self.agent_positions[i] = next_pos
#             x, y = next_pos[1], next_pos[0]
            
#             # Update coverage
#             if self.coverage_maps[i][x, y] == 0:
#                 rewards[i] += 0.1
#                 self.coverage_maps[i][x, y] = 1
                
#             # Victim discovery
#             if self.victim_map[x, y] == 1 and self.victim_found_maps[i][x, y] == 0:
#                 rewards[i] += 1.0
#                 self.victim_found_maps[i][x, y] = 1
#                 self.victims_found[i] += 1
                
#             # Battery update
#             self.batteries[i] -= 0.005
#             self.battery_maps[i][x, y] = self.batteries[i]
            
#             # Risk penalty
#             if np.random.random() < 0.2:
#                 rewards[i] -= 0.05
                
#         self.step_count += 1
#         done = all(terminated) or self.step_count >= 1000
        
#         if self.render_mode == "human":
#             self._render_frame()
            
#         return (
#             tuple([self._get_obs_for(i) for i in range(4)]),
#             tuple(rewards),
#             done,
#             False,
#             {}
#         )

#     def _render_frame(self):
#         """Visualize environment with Pygame"""
#         if self.window is None and self.render_mode == "human":
#             pygame.init()
#             pygame.display.init()
#             self.window = pygame.display.set_mode((self.window_size, self.window_size + 60))
#             self.clock = pygame.time.Clock()

#         canvas = pygame.Surface((self.window_size, self.window_size + 60))
#         canvas.fill((255, 255, 255))
#         pix = self.window_size // self.size
#         grid_offset = 60

#         # Draw grid and elements
#         for y in range(self.size):
#             for x in range(self.size):
#                 rect = pygame.Rect(x * pix, y * pix + grid_offset, pix, pix)
                
#                 # Background
#                 pygame.draw.rect(canvas, (255, 255, 255), rect)
                
#                 # Coverage
#                 if any(cov_map[y, x] for cov_map in self.coverage_maps):
#                     pygame.draw.rect(canvas, (200, 200, 200), rect)
                
#                 # Victims
#                 if self.victim_map[y, x]:
#                     found = any(found_map[y, x] for found_map in self.victim_found_maps)
#                     color = (139, 0, 0) if found else (255, 0, 0)
#                     pygame.draw.rect(canvas, color, rect)
                
#                 # Obstacles
#                 if self.obstacle_map[y, x]:
#                     pygame.draw.rect(canvas, (50, 50, 50), rect)
                
#                 # Grid lines
#                 pygame.draw.rect(canvas, (0, 0, 0), rect, 1)

#         # Draw agents
#         colors = [(0, 100, 255), (0, 200, 0), (255, 100, 0), (200, 0, 200)]
#         for i, pos in enumerate(self.agent_positions):
#             center = (pos[0] * pix + pix//2, pos[1] * pix + pix//2 + grid_offset)
#             pygame.draw.circle(canvas, colors[i], center, pix//3)
            
#             # Draw battery indicator
#             batt_width = int(pix * 0.6 * self.batteries[i])
#             pygame.draw.rect(canvas, (0, 200, 0), 
#                             (center[0] - pix//3, center[1] - pix//2 - 5, 
#                              batt_width, 3))

#         # Draw info
#         font = pygame.font.SysFont('Arial', 14)
#         info_text = [
#             f"Step: {self.step_count}",
#             f"Victims: {sum(self.victims_found)}/{self.total_victims}",
#             " | ".join(f"UAV{i}: {self.victims_found[i]}" for i in range(4))
#         ]
        
#         for i, text in enumerate(info_text):
#             text_surface = font.render(text, True, (0, 0, 0))
#             canvas.blit(text_surface, (10, 10 + i*20))

#         self.window.blit(canvas, (0, 0))
#         pygame.event.pump()
#         pygame.display.update()
#         self.clock.tick(self.metadata["render_fps"])

#     def close(self):
#         if self.window is not None:
#             pygame.display.quit()
#             pygame.quit()

# # ==================== 2. Genetic Algorithm ====================
# class GA_PathOptimizer:
#     def __init__(self, env, pop_size=50):
#         self.env = env
#         self.pop_size = pop_size
#         self.population = []
#         self.fitness_history = []
#         self.best_paths = None
        
#         # Initialize population
#         for _ in range(pop_size):
#             chromosome = {
#                 f"uav{i}": self._generate_path(env.start_positions[i]) 
#                 for i in range(4)
#             }
#             self.population.append(chromosome)
    
#     def _generate_path(self, start_pos, length=100):
#         """Create random valid path"""
#         path = [tuple(start_pos)]  # Convert numpy to tuple
#         for _ in range(length-1):
#             last_pos = path[-1]
#             valid_moves = [
#                 (last_pos[0]+dx, last_pos[1]+dy) 
#                 for dx, dy in [(0,1),(1,0),(0,-1),(-1,0)]
#                 if self._is_valid((last_pos[0]+dx, last_pos[1]+dy))
#             ]
#             if valid_moves:
#                 path.append(random.choice(valid_moves))
#             else:
#                 path.append(last_pos)  # Stay if no valid moves
#         return path
    
#     def _is_valid(self, pos):
#         """Check if position is within bounds and not obstacle"""
#         x, y = pos
#         return (0 <= x < self.env.size and 
#                 0 <= y < self.env.size and 
#                 not self.env.obstacle_map[y, x])
    
#     def fitness(self, chromosome):
#         """Calculate fitness for one chromosome"""
#         # Coverage (Maximize)
#         all_cells = set()
#         victim_count = 0
#         for path in chromosome.values():
#             for (x,y) in path:
#                 all_cells.add((x,y))
#                 if self.env.victim_map[y,x]:
#                     victim_count += 1
        
#         coverage = len(all_cells) / (self.env.size**2)
#         victim_rate = victim_count / self.env.total_victims
        
#         # Overlap Penalty (Minimize)
#         overlap = 0
#         paths = list(chromosome.values())
#         for i in range(4):
#             for j in range(i+1,4):
#                 overlap += len(set(paths[i]) & set(paths[j]))
#         overlap_penalty = -0.3 * (overlap / (self.env.size**2))
        
#         return (0.5 * coverage) + (0.4 * victim_rate) + (0.1 * overlap_penalty)
    
#     def evolve(self, generations=100):
#         """Run GA optimization"""
#         for gen in range(generations):
#             # Evaluate fitness
#             fitness_scores = [self.fitness(c) for c in self.population]
#             self.fitness_history.append(max(fitness_scores))
            
#             # Print progress every generation
#             print(f"Gen {gen}: Best Fitness = {max(fitness_scores):.3f}")
            
#             # Selection (Tournament)
#             new_pop = []
#             for _ in range(self.pop_size):
#                 a, b = random.sample(range(self.pop_size), 2)
#                 winner = a if fitness_scores[a] > fitness_scores[b] else b
#                 new_pop.append(self.population[winner])
            
#             # Crossover (Swap UAV paths between parents)
#             for i in range(0, self.pop_size-1, 2):
#                 if random.random() < 0.7:  # Crossover rate
#                     uav = f"uav{random.randint(0,3)}"
#                     new_pop[i][uav], new_pop[i+1][uav] = new_pop[i+1][uav], new_pop[i][uav]
            
#             # Mutation (Perturb paths)
#             self.population = []
#             for chromo in new_pop:
#                 mutated = {}
#                 for uav, path in chromo.items():
#                     if random.random() < 0.1:  # Mutation rate
#                         idx = random.randint(5, len(path)-1)  # Don't mutate start
#                         new_pos = self._perturb_position(path[idx])
#                         path[idx] = new_pos
#                     mutated[uav] = path
#                 self.population.append(mutated)
        
#         # Store best paths
#         self.best_paths = max(self.population, key=self.fitness)
#         return self.best_paths
    
#     def _perturb_position(self, pos):
#         """Slightly change a path position"""
#         x, y = pos
#         new_x = np.clip(x + random.choice([-1,0,1]), 0, self.env.size-1)
#         new_y = np.clip(y + random.choice([-1,0,1]), 0, self.env.size-1)
#         return (new_x, new_y) if self._is_valid((new_x, new_y)) else pos
    
#     def visualize_paths(self, save_path="ga_optimized_paths.png"):
#         """Plot and save optimized paths"""
#         plt.figure(figsize=(10,10))
        
#         # Draw grid
#         for y in range(self.env.size):
#             for x in range(self.env.size):
#                 if self.env.obstacle_map[y,x]:
#                     plt.fill([x,x+1,x+1,x], [y,y,y+1,y+1], 'k', alpha=0.5)
#                 elif self.env.victim_map[y,x]:
#                     plt.fill([x,x+1,x+1,x], [y,y,y+1,y+1], 'r', alpha=0.3)
        
#         # Draw paths
#         colors = ['b', 'g', 'm', 'c']
#         for i, (uav, path) in enumerate(self.best_paths.items()):
#             xs, ys = zip(*path)
#             plt.plot([x+0.5 for x in xs], [y+0.5 for y in ys], 
#                     color=colors[i], linewidth=2, label=f'UAV {i+1}')
#             plt.scatter(xs[0]+0.5, ys[0]+0.5, color=colors[i], s=100, marker='o')
        
#         plt.legend()
#         plt.title("Optimized UAV Paths (GA)")
#         plt.savefig(save_path)
#         plt.close()

# # ==================== 3. Double DQN ====================
# class DQN(nn.Module):
#     def __init__(self, input_shape, n_actions):
#         super().__init__()
#         self.conv = nn.Sequential(
#             nn.Conv2d(input_shape[0], 32, 3, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(32, 64, 3, padding=1),
#             nn.ReLU()
#         )
#         conv_out_size = self._get_conv_out(input_shape)
#         self.fc = nn.Sequential(
#             nn.Linear(conv_out_size, 512),
#             nn.ReLU(),
#             nn.Linear(512, n_actions)
#         )
    
#     def _get_conv_out(self, shape):
#         o = self.conv(torch.zeros(1, *shape))
#         return int(np.prod(o.size()))
    
#     def forward(self, x):
#         conv_out = self.conv(x).view(x.size()[0], -1)
#         return self.fc(conv_out)

# class DoubleDQNAgent:
#     def __init__(self, input_shape, n_actions, lr=1e-4, gamma=0.99, device=None):
#         self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.online_net = DQN(input_shape, n_actions).to(self.device)
#         self.target_net = DQN(input_shape, n_actions).to(self.device)
#         self.target_net.load_state_dict(self.online_net.state_dict())
        
#         self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
#         self.memory = deque(maxlen=10000)
#         self.gamma = gamma
#         self.step_count = 0
    
#     def select_action(self, state, epsilon):
#         if random.random() < epsilon:
#             return random.randint(0, 3)
#         state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
#         return self.online_net(state_t).argmax().item()
    
#     def store_transition(self, state, action, reward, next_state, done):
#         self.memory.append((state, action, reward, next_state, done))
    
#     def update(self, batch_size=64):
#         if len(self.memory) < batch_size:
#             return
            
#         batch = random.sample(self.memory, batch_size)
#         states, actions, rewards, next_states, dones = zip(*batch)
        
#         states = torch.FloatTensor(np.array(states)).to(self.device)
#         next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
#         actions = torch.LongTensor(actions).to(self.device)
#         rewards = torch.FloatTensor(rewards).to(self.device)
#         dones = torch.FloatTensor(dones).to(self.device)
        
#         # Double DQN update
#         next_actions = self.online_net(next_states).argmax(1)
#         next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1))
#         targets = rewards + self.gamma * next_q.squeeze() * (1 - dones)
        
#         current_q = self.online_net(states).gather(1, actions.unsqueeze(1))
#         loss = F.mse_loss(current_q.squeeze(), targets.detach())
        
#         self.optimizer.zero_grad()
#         loss.backward()
#         self.optimizer.step()
        
#         self.step_count += 1
#         if self.step_count % 1000 == 0:
#             self.target_net.load_state_dict(self.online_net.state_dict())

# # ==================== 4. Training Pipeline ====================
# def train_GA_then_DRL():
#     # Initialize
#     env = MultiAgentGridEnv(size=15, render_mode="human")
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # ===== PHASE 1: GA Path Optimization =====
#     print("=== Phase 1: GA Path Optimization ===")
#     ga_optimizer = GA_PathOptimizer(env, pop_size=50)
#     best_paths = ga_optimizer.evolve(generations=100)
    
#     # Save and visualize
#     ga_optimizer.visualize_paths()
#     with open('best_paths.pkl', 'wb') as f:
#         pickle.dump(best_paths, f)
    
#     # ===== PHASE 2: DRL Training =====
#     print("\n=== Phase 2: DRL Training ===")
#     agents = [DoubleDQNAgent((7,15,15), 4, device=device) for _ in range(4)]
#     epsilon = 1.0
#     epsilon_min = 0.1
#     epsilon_decay = 0.9995
    
#     # Create CSV log file
#     with open('training_log.csv', 'w', newline='') as csvfile:
#         csv_writer = csv.writer(csvfile)
#         csv_writer.writerow(['Episode', 'Epsilon', 'Avg Reward', 'Coverage', 'Victims Found'])
        
#         for episode in range(5):
#             state = env.reset()
#             done = False
#             episode_rewards = [0]*4
            
#             while not done:
#                 actions = []
#                 for i, agent in enumerate(agents):
#                     # Follow GA path 80% of the time (decaying)
#                     if random.random() < 0.8 * (epsilon / epsilon_min):
#                         path_step = env.step_count % len(best_paths[f"uav{i}"])
#                         target_pos = best_paths[f"uav{i}"][path_step]
                        
#                         # Simple movement toward target
#                         current_pos = env.agent_positions[i]
#                         dx = target_pos[0] - current_pos[0]
#                         dy = target_pos[1] - current_pos[1]
#                         if abs(dx) > abs(dy):
#                             action = 0 if dx > 0 else 2  # Right/Left
#                         else:
#                             action = 1 if dy > 0 else 3  # Down/Up
#                     else:
#                         action = agent.select_action(state[i], epsilon)
                    
#                     actions.append(action)
                
#                 next_state, rewards, terminated, truncated, _ = env.step(actions)
#                 done = terminated or truncated
                
#                 # Store experiences
#                 for i, agent in enumerate(agents):
#                     agent.store_transition(state[i], actions[i], rewards[i], next_state[i], done)
#                     agent.update()
                
#                 state = next_state
#                 episode_rewards = [r1 + r2 for r1, r2 in zip(episode_rewards, rewards)]
            
#             # Decay epsilon
#             epsilon = max(epsilon_min, epsilon * epsilon_decay)
            
#             # Calculate metrics
#             coverage = np.mean([np.sum(m) for m in env.coverage_maps])/(env.size**2)
#             victims = sum(env.victims_found)/env.total_victims
            
#             # Log to CSV
#             csv_writer.writerow([
#                 episode, epsilon, np.mean(episode_rewards), coverage, victims
#             ])
            
#             # Print progress
#             if episode % 10 == 0:
#                 print(f"Ep {episode}: ε={epsilon:.3f} | Reward={np.mean(episode_rewards):.1f} "
#                       f"| Cov={coverage:.2%} | Victims={victims:.2%}")
    
#     # Save final models
#     for i, agent in enumerate(agents):
#         torch.save(agent.online_net.state_dict(), f"uav{i}_final.pth")

# # ==================== Main Execution ====================
# if __name__ == "__main__":
#     train_GA_then_DRL()

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import pandas as pd
import matplotlib.pyplot as plt
import pygame
import gym
from gym import spaces
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ================== Genetic Algorithm Optimizer ==================
class GAOptimizer:
    def __init__(self, env_size=15, num_uavs=4, pop_size=50, mutation_rate=0.1):
        self.env_size = env_size
        self.num_uavs = num_uavs
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.generations = 0
        self.best_fitness_history = []
        self.best_chromosome = None
        self.best_fitness = -np.inf
        self.population = [self._init_chromosome() for _ in range(pop_size)]
        
    def _init_chromosome(self):
        chromosome = {'paths': [], 'fitness': -np.inf}
        start_positions = [
            [0, 0], [self.env_size-1, 0], 
            [0, self.env_size-1], [self.env_size-1, self.env_size-1]
        ]
        
        for uav_id in range(self.num_uavs):
            path = [start_positions[uav_id]]
            for _ in range(100):
                move = random.choice([[1,0], [0,1], [-1,0], [0,-1]])
                new_pos = [path[-1][0] + move[0], path[-1][1] + move[1]]
                new_pos[0] = np.clip(new_pos[0], 0, self.env_size-1)
                new_pos[1] = np.clip(new_pos[1], 0, self.env_size-1)
                path.append(new_pos)
            chromosome['paths'].append(path)
        return chromosome
    
    def fitness(self, chromosome, env):
        coverage_maps = [np.zeros((self.env_size, self.env_size)) for _ in range(self.num_uavs)]
        victim_found = [0] * self.num_uavs
        
        for uav_id in range(self.num_uavs):
            path = chromosome['paths'][uav_id]
            for step, (x, y) in enumerate(path[:100]):
                coverage_maps[uav_id][y, x] = 1
                if env.fixed_victims[y, x] == 1:
                    victim_found[uav_id] += 1
        
        total_coverage = np.sum([np.sum(cov_map) for cov_map in coverage_maps])
        coverage_ratio = total_coverage / (self.env_size ** 2)
        
        total_victims = np.sum(env.fixed_victims)
        victim_ratio = np.sum(victim_found) / total_coverage if total_coverage > 0 else 0
        
        overlap_penalty = 0
        for i in range(self.num_uavs):
            for j in range(i+1, self.num_uavs):
                overlap = np.sum(coverage_maps[i] * coverage_maps[j])
                overlap_penalty += overlap
        
        overlap_penalty = overlap_penalty / (self.env_size ** 2)
        fitness = coverage_ratio + victim_ratio - 0.5 * overlap_penalty
        return fitness
    
    def evolve(self, env):
        for chromo in self.population:
            chromo['fitness'] = self.fitness(chromo, env)
        
        self.population.sort(key=lambda x: x['fitness'], reverse=True)
        
        if self.population[0]['fitness'] > self.best_fitness:
            self.best_fitness = self.population[0]['fitness']
            self.best_chromosome = self.population[0].copy()
        
        self.best_fitness_history.append(self.best_fitness)
        self.generations += 1
        
        elite_size = int(self.pop_size * 0.2)
        elites = self.population[:elite_size]
        children = []
        
        while len(children) < self.pop_size - elite_size:
            parent1, parent2 = random.choices(elites, k=2)
            child = {'paths': [], 'fitness': -np.inf}
            for uav_id in range(self.num_uavs):
                child['paths'].append(parent1['paths'][uav_id] if random.random() < 0.5 
                              else parent2['paths'][uav_id].copy())
            children.append(child)
        
        for child in children:
            for uav_id in range(self.num_uavs):
                if random.random() < self.mutation_rate:
                    start = random.randint(0, len(child['paths'][uav_id])//2)
                    for i in range(start, len(child['paths'][uav_id])):
                        if random.random() < 0.3:
                            move = random.choice([[1,0], [0,1], [-1,0], [0,-1]])
                            new_pos = [
                                child['paths'][uav_id][i][0] + move[0],
                                child['paths'][uav_id][i][1] + move[1]
                            ]
                            new_pos[0] = np.clip(new_pos[0], 0, self.env_size-1)
                            new_pos[1] = np.clip(new_pos[1], 0, self.env_size-1)
                            child['paths'][uav_id][i] = new_pos
        
        self.population = elites + children
    
    def plot_optimized_paths(self):
        if not self.best_chromosome:
            print("No optimized paths to plot")
            return
            
        plt.figure(figsize=(10, 10))
        ax = plt.gca()
        ax.set_xticks(np.arange(0, self.env_size, 1))
        ax.set_yticks(np.arange(0, self.env_size, 1))
        ax.grid(color='gray', linestyle='-', linewidth=0.5)
        ax.set_xlim(-0.5, self.env_size-0.5)
        ax.set_ylim(-0.5, self.env_size-0.5)
        ax.set_aspect('equal')
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        markers = ['o', 's', 'D', '^']
        line_styles = ['-', '--', '-.', ':']
        
        for uav_id in range(self.num_uavs):
            path = np.array(self.best_chromosome['paths'][uav_id])
            if len(path) < 2:
                continue
                
            simplified_path = [path[0]]
            for point in path[1:]:
                if not np.array_equal(point, simplified_path[-1]):
                    simplified_path.append(point)
            simplified_path = np.array(simplified_path)
            
            plt.plot(simplified_path[:,0], simplified_path[:,1], 
                    color=colors[uav_id], 
                    linestyle=line_styles[uav_id],
                    linewidth=2.5,
                    label=f'UAV {uav_id+1}')
            
            plt.scatter(simplified_path[0,0], simplified_path[0,1], 
                       color=colors[uav_id], marker=markers[uav_id], 
                       s=150, edgecolors='black', zorder=5)
            plt.scatter(simplified_path[-1,0], simplified_path[-1,1], 
                       color=colors[uav_id], marker=markers[uav_id], 
                       s=150, edgecolors='black', zorder=5)
            
            for i in range(0, len(simplified_path)-1, 5):
                dx = simplified_path[i+1,0] - simplified_path[i,0]
                dy = simplified_path[i+1,1] - simplified_path[i,1]
                if dx != 0 or dy != 0:
                    plt.arrow(simplified_path[i,0], simplified_path[i,1],
                              dx*0.8, dy*0.8,
                              color=colors[uav_id], 
                              head_width=0.3, head_length=0.3,
                              length_includes_head=True,
                              zorder=4)
        
        plt.title(f"Optimized UAV Paths (Generation {self.generations})", fontsize=14)
        plt.xlabel("X Coordinate", fontsize=12)
        plt.ylabel("Y Coordinate", fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        plt.tight_layout()
        plt.savefig("optimized_uav_paths.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_results(self):
        # Save fitness history
        pd.DataFrame({
            'generation': range(self.generations),
            'best_fitness': self.best_fitness_history
        }).to_csv("ga_fitness_history.csv", index=False)
        
        # Plot fitness progression
        plt.figure(figsize=(10, 5))
        plt.plot(self.best_fitness_history)
        plt.title("GA Fitness Progression")
        plt.xlabel("Generation")
        plt.ylabel("Best Fitness")
        plt.grid()
        plt.savefig("ga_fitness_plot.png")
        plt.close()
        
        # Save best chromosome and plot paths
        if self.best_chromosome:
            np.save("best_chromosome.npy", self.best_chromosome)
            self.plot_optimized_paths()

# ================== DQN Model ==================
class DQN(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * input_shape[1] * input_shape[2], 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        return self.net(x)

# ================== Double DQN Agent ==================
class DoubleDQNAgent:
    def __init__(self, input_shape, n_actions, lr=1e-4, gamma=0.99, buffer_size=10000, batch_size=64, target_update=1000):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        
        self.online_net = DQN(input_shape, n_actions).to(device)
        self.target_net = DQN(input_shape, n_actions).to(device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.memory = deque(maxlen=buffer_size)
        self.step_count = 0

    def select_action(self, state, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = self.online_net(state_t)
        return q_values.argmax().item()

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):
        if len(self.memory) < self.batch_size:
            return None
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.from_numpy(np.array(states)).float().to(device)
        actions = torch.tensor(actions).to(device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        next_states = torch.from_numpy(np.array(next_states)).float().to(device)
        dones = torch.tensor(dones, dtype=torch.float32).to(device)

        q_values = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        next_actions = self.online_net(next_states).argmax(1)
        next_q_values = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        targets = rewards + self.gamma * next_q_values * (1 - dones)

        loss = nn.MSELoss()(q_values, targets.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        
        return loss.item()

# ================== Environment ==================
class MultiAgentGridEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(self, render_mode=None, size=15, total_episodes=5000):
        self.size = size
        self.window_size = 720
        self.render_mode = render_mode
        self.total_episodes = total_episodes
        self.window = None
        self.clock = None
        
        self.episode_count = 0
        self.current_epsilon = 1.0
        self.battery_bar_height = 15
        
        self.action_space = spaces.Tuple([spaces.Discrete(4) for _ in range(4)])
        self.observation_space = spaces.Tuple([
            spaces.Box(low=0, high=1, shape=(7, size, size), dtype=np.float32)
            for _ in range(4)
        ])

        self._action_to_direction = {
            0: np.array([1, 0]), 1: np.array([0, 1]),
            2: np.array([-1, 0]), 3: np.array([0, -1])
        }

        self.max_battery = 1.0
        self.battery_decay_rate = 0.0015
        self.action_cost = 0.001
        self.k_wind = 0.01
        self.task_cost = 0.0

        self._generate_static_elements()
        self.total_victims = int(np.sum(self.fixed_victims))

    def _generate_static_elements(self):
        total_cells = self.size * self.size
        num_obstacles = int(0.10 * total_cells)
        num_victims = int(0.08 * total_cells)

        self.fixed_obstacles = np.zeros((self.size, self.size))
        placed = 0
        while placed < num_obstacles:
            x, y = np.random.randint(0, self.size, 2)
            if (x, y) not in [(0, 0), (self.size-1, 0), (0, self.size-1), (self.size-1, self.size-1)] and \
               self.fixed_obstacles[y, x] == 0:
                self.fixed_obstacles[y, x] = 1
                placed += 1

        self.fixed_victims = np.zeros((self.size, self.size))
        placed = 0
        while placed < num_victims:
            x, y = np.random.randint(0, self.size, 2)
            if (x, y) not in [(0, 0), (self.size-1, 0), (0, self.size-1), (self.size-1, self.size-1)] and \
               self.fixed_obstacles[y, x] == 0 and self.fixed_victims[y, x] == 0:
                self.fixed_victims[y, x] = 1
                placed += 1

        directions = list(self._action_to_direction.values())
        self.fixed_wind = {}
        placed = 0
        while placed < 18:
            x, y = np.random.randint(0, self.size, 2)
            if (x, y) not in self.fixed_wind and \
               self.fixed_obstacles[y, x] == 0:
                self.fixed_wind[(x, y)] = {
                    "dir": directions[np.random.choice(4)],
                    "speed": np.random.uniform(0.2, 1.0)
                }
                placed += 1

    def _initialize_maps(self):
        self.agent_positions = [
            np.array([0, 0]), np.array([self.size - 1, 0]),
            np.array([0, self.size - 1]), np.array([self.size - 1, self.size - 1])
        ]

        self.coverage_maps = [np.zeros((self.size, self.size)) for _ in range(4)]
        self.victim_map = self.fixed_victims.copy()
        self.victim_found_maps = [np.zeros((self.size, self.size)) for _ in range(4)]
        self.risk_map = np.random.uniform(0, 1, (self.size, self.size))
        self.battery_maps = [-np.ones((self.size, self.size)) for _ in range(4)]
        self.time_map = -np.ones((self.size, self.size))

        self.obstacle_map = self.fixed_obstacles.copy()
        self.wind_map = self.fixed_wind.copy()

        self.batteries = [self.max_battery for _ in range(4)]
        self.step_count = 0
        self.total_rewards = [0 for _ in range(4)]
        self.victims_found = [0 for _ in range(4)]
        self.energy_consumptions = [0 for _ in range(4)]
        self.risk_exposures = [0 for _ in range(4)]
        self.mission_durations = [0 for _ in range(4)]

    def _move_agent(self, agent_id, action):
        if self.batteries[agent_id] <= 0:
            return 0
        
        pos = self.agent_positions[agent_id]
        move = self._action_to_direction[action]
        next_pos = pos + move
        
        if np.any(next_pos < 0) or np.any(next_pos >= self.size) or self.obstacle_map[next_pos[1], next_pos[0]] == 1:
            next_pos = pos
        
        wind = self.wind_map.get(tuple(pos), {"dir": np.array([0, 0]), "speed": 0})
        wind_cost = self.k_wind * wind["speed"]
        step_cost = self.battery_decay_rate + wind_cost + np.random.normal(0, 0.001)
        
        self.batteries[agent_id] -= step_cost
        self.energy_consumptions[agent_id] += step_cost
        self.agent_positions[agent_id] = next_pos
        
        coverage_map = self.coverage_maps[agent_id]
        battery_map = self.battery_maps[agent_id]
        found_map = self.victim_found_maps[agent_id]
        
        y, x = next_pos[1], next_pos[0]
        reward = 0
        
        if coverage_map[y, x] == 0:
            reward += 1
        
        if self.victim_map[y, x] == 1 and found_map[y, x] == 0:
            found_map[y, x] = 1
            reward += 2
            self.victims_found[agent_id] += 1
        
        risk = self.risk_map[y, x]
        if risk > 0.7:
            reward -= 0.02
            self.risk_exposures[agent_id] += risk
        
        coverage_map[y, x] = 1
        battery_map[y, x] = self.batteries[agent_id]
        self.time_map[y, x] = self.step_count
        
        self.total_rewards[agent_id] += reward
        self.mission_durations[agent_id] = self.step_count
        
        return reward

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._initialize_maps()
        if self.render_mode == "human":
            self._render_frame()
        return tuple(self._get_obs_for(i) for i in range(4))

    def step(self, actions):
        rewards = [self._move_agent(i, actions[i]) for i in range(4)]
        self.step_count += 1
        
        done = all(battery <= 0 for battery in self.batteries)
        
        if self.render_mode == "human":
            self._render_frame()
            
        return (
            tuple(self._get_obs_for(i) for i in range(4)),
            tuple(rewards),
            done,
            False,
            {}
        )

    def _get_obs_for(self, agent_id):
        agent_pos = self.agent_positions[agent_id]
        agent_map = np.zeros((self.size, self.size))
        agent_map[agent_pos[1], agent_pos[0]] = 1
        
        return np.stack([
            agent_map,
            self.coverage_maps[agent_id],
            self.victim_map,
            self.risk_map,
            self.obstacle_map,
            np.clip(self.battery_maps[agent_id], 0, 1),
            np.clip(self.time_map / 1000, 0, 1)
        ])

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size + 60))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size + 60))
        canvas.fill((255, 255, 255))
        pix = self.window_size // self.size
        grid_offset = 40

        pygame.draw.rect(canvas, (230, 230, 230), (0, 0, self.window_size, 40))
        font = pygame.font.SysFont('Arial', 14)

        ep_text = font.render(f"Ep: {self.episode_count}/{self.total_episodes}", True, (0, 0, 0))
        canvas.blit(ep_text, (10, 10))

        victims_text = font.render(
            f"Victims: {' | '.join(f'A{i+1}: {self.victims_found[i]}' for i in range(4))}", 
            True, (0, 0, 0))
        canvas.blit(victims_text, (self.window_size // 2 - 150, 10))

        batt_text = font.render(
            f"Batt: {' | '.join(f'A{i+1}: {self.batteries[i]*100:.0f}%' for i in range(4))}", 
            True, (0, 0, 0))
        canvas.blit(batt_text, (self.window_size - 300, 10))

        for y in range(self.size):
            for x in range(self.size):
                rect = pygame.Rect(x * pix, y * pix + grid_offset, pix, pix)
                pygame.draw.rect(canvas, (255, 255, 255), rect)
                
                if any(cov_map[y, x] for cov_map in self.coverage_maps):
                    pygame.draw.rect(canvas, (200, 200, 200), rect)
                
                if self.victim_map[y, x]:
                    found = any(found_map[y, x] for found_map in self.victim_found_maps)
                    color = (139, 0, 0) if found else (255, 0, 0)  
                    pygame.draw.rect(canvas, color, rect)
                
                if self.obstacle_map[y, x]:
                    pygame.draw.rect(canvas, (50, 50, 50), rect)
                
                pygame.draw.rect(canvas, (0, 0, 0), rect, 1)

        for (x, y), wind in self.wind_map.items():
            center = (x * pix + pix // 2, y * pix + pix // 2 + grid_offset)
            end = (center[0] + int(wind["dir"][0] * 15), center[1] + int(wind["dir"][1] * 15))
            green_intensity = 100 + int(wind["speed"] * 155)
            pygame.draw.line(canvas, (0, green_intensity, 0), center, end, 3)

        agent_colors = [
            (0, 100, 255), (0, 200, 0),
            (255, 100, 0), (200, 0, 200)
        ]
        
        def draw_agent(pos, color):
            center = (pos[0] * pix + pix // 2, pos[1] * pix + pix // 2 + grid_offset)
            points = [
                (center[0], center[1] - pix // 3),
                (center[0] - pix // 4, center[1] + pix // 4),
                (center[0] + pix // 4, center[1] + pix // 4)
            ]
            pygame.draw.polygon(canvas, color, points)
            agent_text = font.render(str(i+1), True, (255, 255, 255))
            text_rect = agent_text.get_rect(center=center)
            canvas.blit(agent_text, text_rect)

        for i, pos in enumerate(self.agent_positions):
            draw_agent(pos, agent_colors[i])

        bar_y = self.window_size + grid_offset - 10
        pygame.draw.rect(canvas, (200, 200, 200), (0, bar_y, self.window_size, self.battery_bar_height))
        avg_battery = sum(self.batteries) / len(self.batteries)
        pygame.draw.rect(canvas, (0, 200, 0), (0, bar_y, self.window_size * avg_battery, self.battery_bar_height))

        self.window.blit(canvas, (0, 0))
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

# ================== Combined Training System ==================
class CoTrainingSystem:
    def __init__(self, env):
        self.env = env
        self.ga = GAOptimizer(env_size=env.size)
        self.agents = [DoubleDQNAgent(input_shape=(7, env.size, env.size), n_actions=4) for _ in range(4)]
        self.episode = 0
        self.phase = 1
        
        # Tracking metrics
        self.ga_fitness_history = []
        self.drl_metrics = {
            'episode': [],
            **{f'agent{i+1}_reward': [] for i in range(4)},
            **{f'coverage_{i+1}': [] for i in range(4)},
            **{f'battery_usage_{i+1}': [] for i in range(4)},
            **{f'risk_exposure_{i+1}': [] for i in range(4)},
            **{f'victims_found_{i+1}': [] for i in range(4)},
            'avg_loss': []
        }
        
    def run_ga_phase(self, generations=50):
        print("=== Starting GA Phase ===")
        self.phase = 1
        
        for gen in range(generations):
            self.ga.evolve(self.env)
            self.ga_fitness_history.append(self.ga.best_fitness)
            
            if gen % 5 == 0:
                print(f"Gen {gen+1}/{generations} - Best Fitness: {self.ga.best_fitness:.2f}")
        
        self.ga.save_results()
        print("=== GA Phase Complete ===")
        
    def run_drl_phase(self, episodes=500):
        print("=== Starting DRL Phase ===")
        self.phase = 2
        
        epsilon = 1.0
        epsilon_min = 0.1
        epsilon_decay = 0.995
        
        for ep in range(episodes):
            state = self.env.reset()
            self.env.episode_count = ep + 1
            done = False
            
            ep_loss = 0
            ep_steps = 0
            
            while not done:
                actions = []
                for i in range(4):
                    if random.random() < epsilon:
                        actions.append(random.randint(0, 3))
                    else:
                        state_t = torch.tensor(state[i], dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            q_values = self.agents[i].online_net(state_t)
                        actions.append(q_values.argmax().item())
                
                next_state, rewards, done, _, _ = self.env.step(actions)
                
                for i in range(4):
                    self.agents[i].store_transition((state[i], actions[i], rewards[i], next_state[i], done))
                    loss = self.agents[i].update()
                    if loss is not None:
                        ep_loss += loss
                
                state = next_state
                ep_steps += 1
            
            epsilon = max(epsilon * epsilon_decay, epsilon_min)
            
            # Record all individual agent metrics
            self.drl_metrics['episode'].append(ep + 1)
            for i in range(4):
                self.drl_metrics[f'agent{i+1}_reward'].append(self.env.total_rewards[i])
                self.drl_metrics[f'coverage_{i+1}'].append(np.sum(self.env.coverage_maps[i]) / (self.env.size ** 2))
                self.drl_metrics[f'battery_usage_{i+1}'].append(1 - (self.env.batteries[i] / self.env.max_battery))
                self.drl_metrics[f'risk_exposure_{i+1}'].append(self.env.risk_exposures[i] / max(1, self.env.step_count))
                self.drl_metrics[f'victims_found_{i+1}'].append(self.env.victims_found[i])
            self.drl_metrics['avg_loss'].append(ep_loss / max(1, ep_steps))
            
            # Print episode summary
            print("="*30 + f" Episode {ep+1} " + "="*30)
            print(f"Rewards: {' | '.join(f'A{i+1}: {self.env.total_rewards[i]:.1f}' for i in range(2))}")
            print(f"Coverage: {' | '.join('A{}: {:.1f}%'.format(i+1, self.drl_metrics['coverage_{}'.format(i+1)][-1]*100) for i in range(2))}")
            print(f"Battery Usage: {' | '.join('A{}: {:.1f}%'.format(i+1, self.drl_metrics['battery_usage_{}'.format(i+1)][-1]*100) for i in range(2))}")
            print(f"Victims Found: {' | '.join(f'A{i+1}: {self.env.victims_found[i]}' for i in range(2))}")
            print(f"Avg Loss: {self.drl_metrics['avg_loss'][-1]:.4f}")
            
            # Save models and metrics periodically
            if (ep + 1) % 100 == 0:
                for i, agent in enumerate(self.agents):
                    torch.save(agent.online_net.state_dict(), f"drl_agent_{i+1}_ep{ep+1}.pth")
                self._save_drl_metrics()
        
        # Final save of all agent models
        for i, agent in enumerate(self.agents):
            torch.save(agent.online_net.state_dict(), f"drl_agent_{i+1}_final.pth")
        self._save_drl_metrics()
        self._plot_drl_metrics()
        print("=== DRL Phase Complete ===")
        
    def _save_drl_metrics(self):
        """Save DRL metrics to CSV"""
        df = pd.DataFrame(self.drl_metrics)
        df.to_csv("drl_training_metrics.csv", index=False)
        
    def _plot_drl_metrics(self):
        """Plot all DRL metrics in a comprehensive dashboard"""
        metrics = [
            ('agent1_reward', 'agent2_reward', 'agent3_reward', 'agent4_reward'),
            ('coverage_1', 'coverage_2', 'coverage_3', 'coverage_4'),
            ('battery_usage_1', 'battery_usage_2', 'battery_usage_3', 'battery_usage_4'),
            ('risk_exposure_1', 'risk_exposure_2', 'risk_exposure_3', 'risk_exposure_4'),
            ('victims_found_1', 'victims_found_2', 'victims_found_3', 'victims_found_4'),
            ('avg_loss',)
        ]
        titles = [
            'Rewards per Agent',
            'Coverage Percentage',
            'Battery Usage',
            'Risk Exposure',
            'Victims Found',
            'Training Loss'
        ]
        
        plt.figure(figsize=(18, 12))
        
        for i, (metric_group, title) in enumerate(zip(metrics, titles)):
            plt.subplot(3, 2, i+1)
            for metric in metric_group:
                if metric in self.drl_metrics:
                    plt.plot(self.drl_metrics['episode'], self.drl_metrics[metric], label=metric)
            plt.title(title)
            plt.xlabel('Episode')
            plt.grid()
            if len(metric_group) > 1:
                plt.legend()
        
        plt.tight_layout()
        plt.savefig("drl_training_metrics.png", dpi=300, bbox_inches='tight')
        plt.close()

# ================== Main Execution ==================
if __name__ == "__main__":
    env = MultiAgentGridEnv(render_mode="human", size=15)
    trainer = CoTrainingSystem(env)
    
    # Phase 1: Genetic Algorithm Optimization
    trainer.run_ga_phase(generations=1)
    
    # Phase 2: DRL Training
    trainer.run_drl_phase(episodes=2)
    
    env.close()