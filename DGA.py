# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import random
# import pickle
# import matplotlib.pyplot as plt
# from collections import deque
# from matplotlib.animation import FuncAnimation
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
#             # np.array([size-1, 0]),     # UAV 2: Top-right
#             # np.array([0, size-1]),     # UAV 3: Bottom-left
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
            
#         return tuple(self._get_obs_for(i) for i in range(4))

#     def step(self, actions):
#         """Execute one environment step"""
#         rewards = [0]*4
#         dones = [False]*4
        
#         for i in range(4):
#             if self.batteries[i] <= 0:
#                 dones[i] = True
#                 continue
                
#             # Movement with wind effect
#             pos = self.agent_positions[i]
#             move = self._action_to_direction[actions[i]]
            
#             # Apply wind if in wind zone
#             wind = self.wind_map.get(tuple(pos), {"dir": np.array([0,0]), "speed":0})
#             move = move + wind["dir"] * wind["speed"] * 0.5  # Wind influence factor
            
#             next_pos = pos + np.round(move).astype(int)
            
#             # Boundary and obstacle check
#             if (np.any(next_pos < 0) or np.any(next_pos >= self.size) or 
#                 self.obstacle_map[next_pos[1], next_pos[0]] == 1):
#                 next_pos = pos
                
#             # Update position
#             self.agent_positions[i] = next_pos
#             x, y = next_pos[1], next_pos[0]  # Note: x,y are flipped for numpy array access
            
#             # Update coverage
#             if self.coverage_maps[i][x, y] == 0:
#                 rewards[i] += 0.1  # Coverage reward
#                 self.coverage_maps[i][x, y] = 1
                
#             # Victim discovery
#             if self.victim_map[x, y] == 1 and self.victim_found_maps[i][x, y] == 0:
#                 rewards[i] += 1.0  # Victim reward
#                 self.victim_found_maps[i][x, y] = 1
#                 self.victims_found[i] += 1
                
#             # Battery update
#             self.batteries[i] -= 0.005  # Base consumption
#             self.battery_maps[i][x, y] = self.batteries[i]
            
#             # Risk penalty (example)
#             if np.random.random() < 0.2:  # 20% chance of risk
#                 rewards[i] -= 0.05
                
#         self.step_count += 1
#         done = all(dones) or self.step_count >= 1000
        
#         if self.render_mode == "human":
#             self._render_frame()
            
#         # In the step method of MultiAgentGridEnv class
#         return (
#         tuple(self._get_obs_for(i) for i in range(4)),
#         tuple(rewards),
#         done,
#         False,  # truncated
#         {}      # info
#     )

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
        
#         # Channel 3: Risk map (example random risks)
#         obs[3] = np.random.uniform(0, 0.5, (self.size, self.size))
        
#         # Channel 4: Obstacle map
#         obs[4] = self.obstacle_map
        
#         # Channel 5: Battery map
#         obs[5] = np.clip(self.battery_maps[agent_id], 0, 1)
        
#         # Channel 6: Time map (normalized)
#         obs[6] = np.full((self.size, self.size), self.step_count / 1000)
        
#         return obs

#     def _render_frame(self):
#         """Visualize environment with Pygame"""
#         if self.window is None and self.render_mode == "human":
#             pygame.init()
#             pygame.display.init()
#             self.window = pygame.display.set_mode((self.window_size, self.window_size + 60))
#         if self.clock is None and self.render_mode == "human":
#             self.clock = pygame.time.Clock()

#         canvas = pygame.Surface((self.window_size, self.window_size + 60))
#         canvas.fill((255, 255, 255))
#         pix = self.window_size // self.size
#         grid_offset = 60

#         # Draw info panel
#         pygame.draw.rect(canvas, (230, 230, 230), (0, 0, self.window_size, 60))
#         font = pygame.font.SysFont('Arial', 14)
        
#         # Draw grid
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

#         # Draw wind
#         for (x, y), wind in self.wind_map.items():
#             center = (x * pix + pix//2, y * pix + pix//2 + grid_offset)
#             end = (center[0] + int(wind["dir"][0] * 15), 
#                    center[1] + int(wind["dir"][1] * 15))
#             pygame.draw.line(canvas, (0, 255, 0), center, end, 2)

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
#     def __init__(self, env, pop_size=150):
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
            
#             # Print progress
#             if gen % 10 == 0:
#                 print(f"Gen {gen}: Best Fitness = {max(fitness_scores):.3f}")
        
#         # Store best paths
#         self.best_paths = max(self.population, key=self.fitness)
#         return self.best_paths
    
#     def _perturb_position(self, pos):
#         """Slightly change a path position"""
#         x, y = pos
#         new_x = np.clip(x + random.choice([-1,0,1]), 0, self.env.size-1)
#         new_y = np.clip(y + random.choice([-1,0,1]), 0, self.env.size-1)
#         return (new_x, new_y) if self._is_valid((new_x, new_y)) else pos
    
#     def visualize_paths(self):
#         """Plot optimized paths"""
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
#         plt.show()
        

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
    
#     # Clear any remaining plots
#     plt.close('all')
    
#     # ===== PHASE 2: DRL Training =====
#     print("\n=== Phase 2: DRL Training ===")
#     print("Initializing DRL agents...")  # Add debug print
#     agents = [DoubleDQNAgent((7,15,15), 4, device=device) for _ in range(4)]
#     epsilon = 1.0
#     epsilon_min = 0.1
#     epsilon_decay = 0.9995
    
#     print("Starting training loop...")  # Add debug print
#     for episode in range(5):
#         state = env.reset()
#         done = False
#         episode_rewards = [0]*4
        
#         while not done:
#             actions = []
#             for i, agent in enumerate(agents):
#                 # Follow GA path 80% of the time (decaying)
#                 if random.random() < 0.8 * (epsilon / epsilon_min):
#                     path_step = env.step_count % len(best_paths[f"uav{i}"])
#                     target_pos = best_paths[f"uav{i}"][path_step]
                    
#                     # Simple movement toward target
#                     current_pos = env.agent_positions[i]
#                     dx = target_pos[0] - current_pos[0]
#                     dy = target_pos[1] - current_pos[1]
#                     if abs(dx) > abs(dy):
#                         action = 0 if dx > 0 else 2  # Right/Left
#                     else:
#                         action = 1 if dy > 0 else 3  # Down/Up
#                 else:
#                     action = agent.select_action(state[i], epsilon)
                
#                 actions.append(action)
            
#                 next_state, rewards, terminated, truncated, _ = env.step(actions)
#                 done = terminated or truncated
            
#             # Store experiences
#             for i, agent in enumerate(agents):
#                 agent.store_transition(state[i], actions[i], rewards[i], next_state[i], done)
#                 agent.update()
            
#             state = next_state
#             episode_rewards = [r1 + r2 for r1, r2 in zip(episode_rewards, rewards)]
        
#         # Decay epsilon
#         epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
#         # Logging
#         if episode % 10 == 0:  # Changed from 100 to 10 for more frequent updates
#             coverage = np.mean([np.sum(m) for m in env.coverage_maps])/(env.size**2)
#             victims = sum(env.victims_found)/env.total_victims
#             print(f"Ep {episode}: ε={epsilon:.3f} | Reward={np.mean(episode_rewards):.1f} "
#                   f"| Cov={coverage:.2%} | Victims={victims:.2%}")
    
#     # Save final models
#     for i, agent in enumerate(agents):
#         torch.save(agent.online_net.state_dict(), f"uav{i}_final.pth")

# # ==================== Main Execution ====================
# if __name__ == "__main__":
#     train_GA_then_DRL()


import numpy as np
import random
import matplotlib.pyplot as plt

# ==================== 1. Environment ====================
class MultiAgentGridEnv:
    def __init__(self, size=15):
        self.size = size
        
        # Agents start positions (only 2 UAVs now)
        self.start_positions = [
            np.array([0, 0]),          # UAV 1: Top-left
            np.array([size-1, size-1]) # UAV 2: Bottom-right
        ]
        
        # Movement directions
        self._action_to_direction = {
            0: np.array([1, 0]),   # Right
            1: np.array([0, 1]),    # Down
            2: np.array([-1, 0]),   # Left
            3: np.array([0, -1])    # Up
        }
        
        # Initialize environment
        self._generate_static_elements()

    def _generate_static_elements(self):
        """Create obstacles and victims"""
        # 10% obstacles (avoid corners)
        self.obstacle_map = np.zeros((self.size, self.size))
        num_obstacles = int(0.10 * self.size ** 2)
        placed = 0
        while placed < num_obstacles:
            x, y = np.random.randint(0, self.size, 2)
            if (x, y) not in [(p[0], p[1]) for p in self.start_positions] and self.obstacle_map[y, x] == 0:
                self.obstacle_map[y, x] = 1
                placed += 1

        # 8% victims
        self.victim_map = np.zeros((self.size, self.size))
        num_victims = int(0.08 * self.size ** 2)
        placed = 0
        while placed < num_victims:
            x, y = np.random.randint(0, self.size, 2)
            if self.obstacle_map[y, x] == 0 and self.victim_map[y, x] == 0:
                self.victim_map[y, x] = 1
                placed += 1
        self.total_victims = num_victims

    def _is_valid(self, pos):
        """Check if position is within bounds and not obstacle"""
        x, y = pos
        return (0 <= x < self.size and 
                0 <= y < self.size and 
                not self.obstacle_map[y, x])

# ==================== 2. Genetic Algorithm ====================
class GA_PathOptimizer:
    def __init__(self, env, pop_size=150):
        self.env = env
        self.pop_size = pop_size
        self.population = []
        self.fitness_history = []
        self.best_paths = None
        
        # Initialize population
        for _ in range(pop_size):
            chromosome = {
                f"uav{i}": self._generate_path(env.start_positions[i]) 
                for i in range(2)  # Only 2 UAVs now
            }
            self.population.append(chromosome)
    
    def _generate_path(self, start_pos, length=225):
        """Create random valid path"""
        path = [tuple(start_pos)]  # Convert numpy to tuple
        for _ in range(length-1):
            last_pos = path[-1]
            valid_moves = [
                (last_pos[0]+dx, last_pos[1]+dy) 
                for dx, dy in [(0,1),(1,0),(0,-1),(-1,0)]
                if self._is_valid((last_pos[0]+dx, last_pos[1]+dy))
            ]
            if valid_moves:
                path.append(random.choice(valid_moves))
            else:
                path.append(last_pos)  # Stay if no valid moves
        return path
    
    def _is_valid(self, pos):
        """Check if position is within bounds and not obstacle"""
        x, y = pos
        return (0 <= x < self.env.size and 
                0 <= y < self.env.size and 
                not self.env.obstacle_map[y, x])
    
    def fitness(self, chromosome):
        """Calculate fitness for one chromosome"""
        # Coverage (Maximize)
        all_cells = set()
        victim_count = 0
        for path in chromosome.values():
            for (x,y) in path:
                all_cells.add((x,y))
                if self.env.victim_map[y,x]:
                    victim_count += 1
        
        coverage = len(all_cells) / (self.env.size**2)
        victim_rate = victim_count / self.env.total_victims
        
        # Overlap Penalty (Minimize)
        overlap = 0
        paths = list(chromosome.values())
        for i in range(2):  # Only 2 UAVs now
            for j in range(i+1,2):
                overlap += len(set(paths[i]) & set(paths[j]))
        overlap_penalty = -0.3 * (overlap / (self.env.size**2))
        
        return (0.5 * coverage) + (0.4 * victim_rate) + (0.1 * overlap_penalty)
    
    def evolve(self, generations=200):  # Increased generations for better coverage
        """Run GA optimization"""
        for gen in range(generations):
            # Evaluate fitness
            fitness_scores = [self.fitness(c) for c in self.population]
            self.fitness_history.append(max(fitness_scores))
            
            # Selection (Tournament)
            new_pop = []
            for _ in range(self.pop_size):
                a, b = random.sample(range(self.pop_size), 2)
                winner = a if fitness_scores[a] > fitness_scores[b] else b
                new_pop.append(self.population[winner])
            
            # Crossover (Swap UAV paths between parents)
            for i in range(0, self.pop_size-1, 2):
                if random.random() < 0.7:  # Crossover rate
                    uav = f"uav{random.randint(0,1)}"  # Only 2 UAVs now
                    new_pop[i][uav], new_pop[i+1][uav] = new_pop[i+1][uav], new_pop[i][uav]
            
            # Mutation (Perturb paths)
            self.population = []
            for chromo in new_pop:
                mutated = {}
                for uav, path in chromo.items():
                    if random.random() < 0.1:  # Mutation rate
                        idx = random.randint(5, len(path)-1)  # Don't mutate start
                        new_pos = self._perturb_position(path[idx])
                        path[idx] = new_pos
                    mutated[uav] = path
                self.population.append(mutated)
            
            # Print progress
            if gen % 10 == 0:
                print(f"Gen {gen}: Best Fitness = {max(fitness_scores):.3f}")
        
        # Store best paths
        self.best_paths = max(self.population, key=self.fitness)
        return self.best_paths
    
    def _perturb_position(self, pos):
        """Slightly change a path position"""
        x, y = pos
        new_x = np.clip(x + random.choice([-1,0,1]), 0, self.env.size-1)
        new_y = np.clip(y + random.choice([-1,0,1]), 0, self.env.size-1)
        return (new_x, new_y) if self._is_valid((new_x, new_y)) else pos
    
    def visualize_paths(self):
        """Plot optimized paths"""
        plt.figure(figsize=(10,10))
        
        # Draw grid
        for y in range(self.env.size):
            for x in range(self.env.size):
                if self.env.obstacle_map[y,x]:
                    plt.fill([x,x+1,x+1,x], [y,y,y+1,y+1], 'k', alpha=0.5)
                elif self.env.victim_map[y,x]:
                    plt.fill([x,x+1,x+1,x], [y,y,y+1,y+1], 'r', alpha=0.3)
        
        # Draw paths
        colors = ['b', 'g']  # Only 2 colors now
        for i, (uav, path) in enumerate(self.best_paths.items()):
            xs, ys = zip(*path)
            plt.plot([x+0.5 for x in xs], [y+0.5 for y in ys], 
                    color=colors[i], linewidth=2, label=f'UAV {i+1}')
            plt.scatter(xs[0]+0.5, ys[0]+0.5, color=colors[i], s=100, marker='o')
        
        plt.legend()
        plt.title("Optimized UAV Paths (GA)")
        plt.xticks(np.arange(0, 16, 1))
        plt.yticks(np.arange(0, 16, 1))
        plt.grid(True)
        plt.show()

# ==================== Main Execution ====================
if __name__ == "__main__":
    # Initialize environment with 2 UAVs
    env = MultiAgentGridEnv(size=15)
    
    # Run GA optimization
    print("=== GA Path Optimization ===")
    ga_optimizer = GA_PathOptimizer(env, pop_size=150)
    best_paths = ga_optimizer.evolve(generations=200)  # Increased generations
    
    # Visualize the optimized paths
    ga_optimizer.visualize_paths()