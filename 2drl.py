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
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ================== Genetic Algorithm Optimizer ==================
class GAOptimizer:
    def __init__(self, env_size=15, num_uavs=2, pop_size=50, mutation_rate=0.1):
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
            [0, 0],  # UAV 1: top-left
            [self.env_size-1, self.env_size-1]  # UAV 2: bottom-right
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
        # Calculate fitness for all chromosomes
        for chromo in self.population:
            chromo['fitness'] = self.fitness(chromo, env)
        
        # Sort by fitness
        self.population.sort(key=lambda x: x['fitness'], reverse=True)
        
        # Track best fitness
        current_best = self.population[0]['fitness']
        if current_best > self.best_fitness:
            self.best_fitness = current_best
            self.best_chromosome = self.population[0].copy()
        
        # Update history
        self.best_fitness_history.append(current_best)
        self.generations += 1
        
        # Selection and reproduction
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
        
        # Mutation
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
        
        # New population
        self.population = elites + children
    
    def plot_optimized_paths(self):
        """Plot the optimized paths for the best chromosome"""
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
        
        colors = ['#1f77b4', '#ff7f0e']  # Different colors for each UAV
        markers = ['o', 's']  # Different markers for start/end points
        line_styles = ['-', '--']  # Different line styles
        
        for uav_id in range(self.num_uavs):
            path = np.array(self.best_chromosome['paths'][uav_id])
            if len(path) < 2:
                continue
                
            # Simplify path by removing consecutive duplicates
            simplified_path = [path[0]]
            for point in path[1:]:
                if not np.array_equal(point, simplified_path[-1]):
                    simplified_path.append(point)
            simplified_path = np.array(simplified_path)
            
            # Plot path
            plt.plot(simplified_path[:,0], simplified_path[:,1], 
                    color=colors[uav_id], 
                    linestyle=line_styles[uav_id],
                    linewidth=2.5,
                    label=f'UAV {uav_id+1}')
            
            # Mark start and end points
            plt.scatter(simplified_path[0,0], simplified_path[0,1], 
                       color=colors[uav_id], marker=markers[uav_id], 
                       s=150, edgecolors='black', zorder=5)
            plt.scatter(simplified_path[-1,0], simplified_path[-1,1], 
                       color=colors[uav_id], marker=markers[uav_id], 
                       s=150, edgecolors='black', zorder=5)
            
            # Add direction arrows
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
        plt.savefig("2optimized_uav_paths.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_results(self):
        """Save all GA results to files"""
        # Only save if we have data
        if len(self.best_fitness_history) == 0:
            print("Warning: No fitness history to save")
            return
            
        # Ensure matching array lengths
        generations = len(self.best_fitness_history)
        pd.DataFrame({
            'generation': range(1, generations + 1),
            'best_fitness': self.best_fitness_history
        }).to_csv("2ga_fitness_history.csv", index=False)
        
        # Plot fitness progression
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, generations + 1), self.best_fitness_history)
        plt.title("GA Fitness Progression")
        plt.xlabel("Generation")
        plt.ylabel("Best Fitness")
        plt.grid()
        plt.savefig("2ga_fitness_plot.png")
        plt.close()
        
        # Save best chromosome and plot paths
        if self.best_chromosome:
            np.save("2best_chromosome.npy", self.best_chromosome)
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

# ================== Environment (2 Agents) ==================
class TwoAgentGridEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None, size=15, total_episodes=5000):
        self.size = size
        self.window_size = 720
        self.render_mode = render_mode
        self.total_episodes = total_episodes
        self.window = None
        self.clock = None
        self.num_agents = 2  # Only 2 agents
        
        self.episode_count = 0
        self.current_epsilon = 1.0
        self.battery_bar_height = 15
        
        # Action space for 2 agents
        self.action_space = spaces.Tuple([spaces.Discrete(4) for _ in range(2)])
        
        # Observation space for 2 agents
        self.observation_space = spaces.Tuple([
            spaces.Box(low=0, high=1, shape=(7, size, size), dtype=np.float32)
            for _ in range(2)
        ])

        self._action_to_direction = {
            0: np.array([1, 0]),   # Right
            1: np.array([0, 1]),   # Down
            2: np.array([-1, 0]),  # Left
            3: np.array([0, -1])   # Up
        }

        # Battery parameters
        self.max_battery = 1.0
        self.battery_decay_rate = 0.0015
        self.action_cost = 0.001
        self.k_wind = 0.01
        self.task_cost = 0.0

        # Initialize maps
        self._generate_static_elements()
        self.total_victims = int(np.sum(self.fixed_victims))

    def _generate_static_elements(self):
        total_cells = self.size * self.size
        num_obstacles = int(0.10 * total_cells)
        num_victims = int(0.08 * total_cells)

        # Place obstacles (avoid corners)
        self.fixed_obstacles = np.zeros((self.size, self.size))
        placed = 0
        while placed < num_obstacles:
            x, y = np.random.randint(0, self.size, 2)
            if (x, y) not in [(0, 0), (self.size-1, 0), (0, self.size-1), (self.size-1, self.size-1)] and \
               self.fixed_obstacles[y, x] == 0:
                self.fixed_obstacles[y, x] = 1
                placed += 1

        # Place victims 
        self.fixed_victims = np.zeros((self.size, self.size))
        placed = 0
        while placed < num_victims:
            x, y = np.random.randint(0, self.size, 2)
            if (x, y) not in [(0, 0), (self.size-1, 0), (0, self.size-1), (self.size-1, self.size-1)] and \
               self.fixed_obstacles[y, x] == 0 and self.fixed_victims[y, x] == 0:
                self.fixed_victims[y, x] = 1
                placed += 1

        # Place wind 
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
        """Initialize positions for 2 agents (top-left and bottom-right)"""
        self.agent_positions = [
            np.array([0, 0]),                    # Top-left (Agent 1)
            np.array([self.size-1, self.size-1]) # Bottom-right (Agent 2)
        ]

        # Initialize coverage maps for each agent
        self.coverage_maps = [np.zeros((self.size, self.size)) for _ in range(2)]
        self.victim_map = self.fixed_victims.copy()
        self.victim_found_maps = [np.zeros((self.size, self.size)) for _ in range(2)]
        self.risk_map = np.random.uniform(0, 1, (self.size, self.size))
        self.battery_maps = [-np.ones((self.size, self.size)) for _ in range(2)]
        self.time_map = -np.ones((self.size, self.size))

        self.obstacle_map = self.fixed_obstacles.copy()
        self.wind_map = self.fixed_wind.copy()

        # Initialize battery levels
        self.batteries = [self.max_battery for _ in range(2)]
        self.step_count = 0
        self.total_rewards = [0 for _ in range(2)]
        self.victims_found = [0 for _ in range(2)]
        self.energy_consumptions = [0 for _ in range(2)]
        self.risk_exposures = [0 for _ in range(2)]
        self.mission_durations = [0 for _ in range(2)]

    def _move_agent(self, agent_id, action):
        if self.batteries[agent_id] <= 0:
            return 0  # No reward if battery is dead
        
        pos = self.agent_positions[agent_id]
        move = self._action_to_direction[action]
        next_pos = pos + move
        
        # Boundary and obstacle check
        if np.any(next_pos < 0) or np.any(next_pos >= self.size) or self.obstacle_map[next_pos[1], next_pos[0]] == 1:
            next_pos = pos  # Don't move if hitting boundary or obstacle
        
        # Wind effect
        wind = self.wind_map.get(tuple(pos), {"dir": np.array([0, 0]), "speed": 0})
        wind_cost = self.k_wind * wind["speed"]
        step_cost = self.battery_decay_rate + wind_cost + np.random.normal(0, 0.001)
        
        # Update battery and position
        self.batteries[agent_id] -= step_cost
        self.energy_consumptions[agent_id] += step_cost
        self.agent_positions[agent_id] = next_pos
        
        # Get references to this agent's maps
        coverage_map = self.coverage_maps[agent_id]
        battery_map = self.battery_maps[agent_id]
        found_map = self.victim_found_maps[agent_id]
        
        y, x = next_pos[1], next_pos[0]
        reward = 0
        
        # Coverage reward
        if coverage_map[y, x] == 0:
            reward += 1
        
        # Victim discovery reward
        if self.victim_map[y, x] == 1 and found_map[y, x] == 0:
            found_map[y, x] = 1
            reward += 2
            self.victims_found[agent_id] += 1
        
        # Risk penalty
        risk = self.risk_map[y, x]
        if risk > 0.7:
            reward -= 0.02
            self.risk_exposures[agent_id] += risk
        
        # Update maps
        coverage_map[y, x] = 1
        battery_map[y, x] = self.batteries[agent_id]
        self.time_map[y, x] = self.step_count
        
        # Update total rewards and metrics
        self.total_rewards[agent_id] += reward
        self.mission_durations[agent_id] = self.step_count
        
        return reward

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._initialize_maps()
        if self.render_mode == "human":
            self._render_frame()
        return tuple(self._get_obs_for(i) for i in range(2))

    def step(self, actions):
        rewards = [self._move_agent(i, actions[i]) for i in range(2)]
        self.step_count += 1
        
        # Episode is done when all batteries are depleted
        done = all(battery <= 0 for battery in self.batteries)
        
        if self.render_mode == "human":
            self._render_frame()
            
        return (
            tuple(self._get_obs_for(i) for i in range(2)),  # Observations
            tuple(rewards),                                 # Rewards
            done,                                           # Done flag
            False,                                          # Truncated flag
            {}                                              # Additional info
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

        # Draw info panel
        pygame.draw.rect(canvas, (230, 230, 230), (0, 0, self.window_size, 40))
        font = pygame.font.SysFont('Arial', 14)

        # Episode info
        ep_text = font.render(f"Ep: {self.episode_count}/{self.total_episodes}", True, (0, 0, 0))
        canvas.blit(ep_text, (10, 10))

        # Victims found
        victims_text = font.render(
            f"Victims: A1: {self.victims_found[0]} | A2: {self.victims_found[1]}", 
            True, (0, 0, 0))
        canvas.blit(victims_text, (self.window_size // 2 - 100, 10))

        # Battery info
        batt_text = font.render(
            f"Batt: A1: {self.batteries[0]*100:.0f}% | A2: {self.batteries[1]*100:.0f}%", 
            True, (0, 0, 0))
        canvas.blit(batt_text, (self.window_size - 250, 10))

        # Draw grid
        for y in range(self.size):
            for x in range(self.size):
                rect = pygame.Rect(x * pix, y * pix + grid_offset, pix, pix)
                pygame.draw.rect(canvas, (255, 255, 255), rect)
                
                # Coverage (any agent)
                if any(cov_map[y, x] for cov_map in self.coverage_maps):
                    pygame.draw.rect(canvas, (200, 200, 200), rect)
                
                # Victims
                if self.victim_map[y, x]:
                    found = any(found_map[y, x] for found_map in self.victim_found_maps)
                    color = (139, 0, 0) if found else (255, 0, 0)  
                    pygame.draw.rect(canvas, color, rect)
                
                # Obstacles
                if self.obstacle_map[y, x]:
                    pygame.draw.rect(canvas, (50, 50, 50), rect)
                
                pygame.draw.rect(canvas, (0, 0, 0), rect, 1)

        # Draw wind
        for (x, y), wind in self.wind_map.items():
            center = (x * pix + pix // 2, y * pix + pix // 2 + grid_offset)
            end = (center[0] + int(wind["dir"][0] * 15), center[1] + int(wind["dir"][1] * 15))
            green_intensity = 100 + int(wind["speed"] * 155)
            pygame.draw.line(canvas, (0, green_intensity, 0), center, end, 3)

        # Draw agents with different colors
        agent_colors = [
            (0, 100, 255),   # Agent 1: Blue (top-left)
            (200, 0, 200)    # Agent 2: Purple (bottom-right)
        ]
        
        def draw_agent(pos, color):
            center = (pos[0] * pix + pix // 2, pos[1] * pix + pix // 2 + grid_offset)
            points = [
                (center[0], center[1] - pix // 3),
                (center[0] - pix // 4, center[1] + pix // 4),
                (center[0] + pix // 4, center[1] + pix // 4)
            ]
            pygame.draw.polygon(canvas, color, points)
            # Add agent number
            agent_text = font.render(str(i+1), True, (255, 255, 255))
            text_rect = agent_text.get_rect(center=center)
            canvas.blit(agent_text, text_rect)

        for i, pos in enumerate(self.agent_positions):
            draw_agent(pos, agent_colors[i])

        # Draw average battery bar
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
        self.agents = [DoubleDQNAgent(input_shape=(7, env.size, env.size), n_actions=4) for _ in range(2)]
        self.episode = 0
        self.phase = 1
        
        # Tracking metrics for 2 agents
        self.drl_metrics = {
            'episode': [],
            'agent1_reward': [], 'agent2_reward': [],
            'coverage_1': [], 'coverage_2': [],
            'battery_usage_1': [], 'battery_usage_2': [],
            'risk_exposure_1': [], 'risk_exposure_2': [],
            'victims_found_1': [], 'victims_found_2': [],
            'avg_loss': []
        }
        
    def run_ga_phase(self, generations=50):
        print("=== Starting GA Phase ===")
        self.phase = 1
    
    # Initialize fitness history if it doesn't exist
        if not hasattr(self.ga, 'best_fitness_history'):
            self.ga.best_fitness_history = []
    
        for gen in range(generations):
            self.ga.evolve(self.env)
        
        if gen % 5 == 0 or gen == generations - 1:
            print(f"Gen {gen+1}/{generations} - Best Fitness: {self.ga.best_fitness:.2f}")
    
    # Only save if we actually ran generations
        if generations > 0:
            self.ga.save_results()
        print("=== GA Phase Complete ===")
        
    def run_drl_phase(self, episodes=500):
        """Phase 2: DRL Training for 2 agents"""
        print("=== Starting DRL Phase (2 Agents) ===")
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
                for i in range(2):
                    if random.random() < epsilon:
                        actions.append(random.randint(0, 3))
                    else:
                        state_t = torch.tensor(state[i], dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            q_values = self.agents[i].online_net(state_t)
                        actions.append(q_values.argmax().item())
                
                next_state, rewards, done, _, _ = self.env.step(actions)
                
                for i in range(2):
                    self.agents[i].store_transition((state[i], actions[i], rewards[i], next_state[i], done))
                    loss = self.agents[i].update()
                    if loss is not None:
                        ep_loss += loss
                
                state = next_state
                ep_steps += 1
            
            epsilon = max(epsilon * epsilon_decay, epsilon_min)
            
            # Record all metrics for 2 agents
            self.drl_metrics['episode'].append(ep + 1)
            self.drl_metrics['agent1_reward'].append(self.env.total_rewards[0])
            self.drl_metrics['agent2_reward'].append(self.env.total_rewards[1])
            self.drl_metrics['coverage_1'].append(np.sum(self.env.coverage_maps[0]) / (self.env.size ** 2))
            self.drl_metrics['coverage_2'].append(np.sum(self.env.coverage_maps[1]) / (self.env.size ** 2))
            self.drl_metrics['battery_usage_1'].append(1 - (self.env.batteries[0] / self.env.max_battery))
            self.drl_metrics['battery_usage_2'].append(1 - (self.env.batteries[1] / self.env.max_battery))
            self.drl_metrics['risk_exposure_1'].append(self.env.risk_exposures[0] / max(1, self.env.step_count))
            self.drl_metrics['risk_exposure_2'].append(self.env.risk_exposures[1] / max(1, self.env.step_count))
            self.drl_metrics['victims_found_1'].append(self.env.victims_found[0])
            self.drl_metrics['victims_found_2'].append(self.env.victims_found[1])
            self.drl_metrics['avg_loss'].append(ep_loss / max(1, ep_steps))
            
            # Print episode summary
            print("="*30 + f" Episode {ep+1} " + "="*30)
            print(f"A1 Reward: {self.env.total_rewards[0]:.1f} | A2 Reward: {self.env.total_rewards[1]:.1f}")
            print(f"A1 Coverage: {self.drl_metrics['coverage_1'][-1]*100:.1f}% | A2 Coverage: {self.drl_metrics['coverage_2'][-1]*100:.1f}%")
            print(f"A1 Battery: {self.drl_metrics['battery_usage_1'][-1]*100:.1f}% | A2 Battery: {self.drl_metrics['battery_usage_2'][-1]*100:.1f}%")
            print(f"A1 Victims: {self.env.victims_found[0]} | A2 Victims: {self.env.victims_found[1]}")
            print(f"Avg Loss: {self.drl_metrics['avg_loss'][-1]:.4f}")
            
            # Save models and metrics periodically
            if (ep + 1) % 100 == 0 or ep == episodes - 1:
                for i, agent in enumerate(self.agents):
                    torch.save(agent.online_net.state_dict(), f"2drl_agent_{i+1}_ep{ep+1}.pth")
                self._save_drl_metrics()
                self._plot_drl_metrics()
        
        print("=== DRL Phase Complete ===")
        
    def _save_drl_metrics(self):
        """Save DRL metrics to CSV"""
        df = pd.DataFrame(self.drl_metrics)
        df.to_csv("2drl_training_metrics.csv", index=False)
        
    def _plot_drl_metrics(self):
        """Plot all DRL metrics for 2 agents"""
        plt.figure(figsize=(15, 10))
        
        # Agent 1 metrics
        plt.subplot(2, 3, 1)
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['agent1_reward'], 'b', label='Agent 1')
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['agent2_reward'], 'r', label='Agent 2')
        plt.title("Rewards")
        plt.xlabel("Episode")
        plt.legend()
        plt.grid()
        
        # Coverage
        plt.subplot(2, 3, 2)
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['coverage_1'], 'b', label='Agent 1')
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['coverage_2'], 'r', label='Agent 2')
        plt.title("Coverage %")
        plt.xlabel("Episode")
        plt.legend()
        plt.grid()
        
        # Battery Usage
        plt.subplot(2, 3, 3)
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['battery_usage_1'], 'b', label='Agent 1')
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['battery_usage_2'], 'r', label='Agent 2')
        plt.title("Battery Usage %")
        plt.xlabel("Episode")
        plt.legend()
        plt.grid()
        
        # Risk Exposure
        plt.subplot(2, 3, 4)
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['risk_exposure_1'], 'b', label='Agent 1')
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['risk_exposure_2'], 'r', label='Agent 2')
        plt.title("Risk Exposure")
        plt.xlabel("Episode")
        plt.legend()
        plt.grid()
        
        # Victims Found
        plt.subplot(2, 3, 5)
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['victims_found_1'], 'b', label='Agent 1')
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['victims_found_2'], 'r', label='Agent 2')
        plt.title("Victims Found")
        plt.xlabel("Episode")
        plt.legend()
        plt.grid()
        
        # Training Loss
        plt.subplot(2, 3, 6)
        plt.plot(self.drl_metrics['episode'], self.drl_metrics['avg_loss'], 'g')
        plt.title("Training Loss")
        plt.xlabel("Episode")
        plt.grid()
        
        plt.tight_layout()
        plt.savefig("2drl_training_metrics.png", dpi=300, bbox_inches='tight')
        plt.close()

# ================== Main Execution ==================
if __name__ == "__main__":
    env = TwoAgentGridEnv(render_mode="human", size=15)
    trainer = CoTrainingSystem(env)
    
    # Phase 1: Genetic Algorithm Optimization
    trainer.run_ga_phase(generations=500)
    
    # Phase 2: DRL Training
    trainer.run_drl_phase(episodes=5000)
    
    env.close()