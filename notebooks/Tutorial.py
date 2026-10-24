import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from PIL import Image  # Used to compile and save frames into an animated GIF

# Import Flatland environment & rendering components
from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_generators import rail_from_manual_specifications_generator
from flatland.envs.schedule_generators import random_schedule_generator
from flatland.envs.observations import TreeObsForRailEnv
from flatland.utils.rend_rr import RenderTool

# ==========================================
# 1. Custom NEC Track Specifications Matrix
# ==========================================
# Cell shorthand: (cell_type, rotation)[cite: 1]
E    = (0, 0)     # Empty cell[cite: 1]
S_H  = (1, 90)    # Straight Horizontal Track[cite: 1]
SW_1 = (2, 0)     # Switch diverging[cite: 1]
SW_2 = (2, 90)    # Switch converging[cite: 1]
SW_3 = (2, 180)   # Switch diverging opposite[cite: 1]
SW_4 = (2, 270)   # Switch converging opposite[cite: 1]
D_E  = (7, 270)   # Dead End / Portal Terminus[cite: 1]

# 4-row layout:
# Col 0-2: Newark Penn (4 tracks)
# Col 3-4: SWIFT Interlocking (4 tracks merging into 2 tracks)
# Col 5-6: Sawtooth Bridge & Portal Bridge (2-track bottleneck)
# Col 7-9: Secaucus Junction (Fan-out into 4 station platform tracks for stoppages)
# Col 10-12: North River Tunnel (Funneled back to 2 tracks, ending at Eastern Portal)
specs = [
    # Track 1 (Top / M&E Line)
    [D_E, S_H, S_H, SW_2, E,   E,   E,   (8, 180), S_H,  SW_2, E,   E,   E  ],
    
    # Track 2 (Mainline Eastbound)
    [D_E, S_H, S_H, SW_2, S_H, S_H, SW_1, S_H,     S_H,  SW_2, S_H, S_H, D_E],
    
    # Track 3 (Mainline Westbound)
    [D_E, S_H, S_H, SW_1, S_H, S_H, SW_3, S_H,     S_H,  SW_4, S_H, S_H, D_E],
    
    # Track 4 (Bottom Local Track)
    [D_E, S_H, S_H, SW_1, E,   E,   E,   (8, 0),   S_H,  SW_4, E,   E,   E  ]
]

# ==========================================
# 2. Deep Q-Network Architecture & Agent
# ==========================================
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.batch_size = 32

        self.model = QNetwork(state_size, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values[0]).item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
                target = reward + self.gamma * torch.max(self.model(next_state_tensor)[0]).item()

            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            target_f = self.model(state_tensor)
            target_f[0][action] = target

            self.optimizer.zero_grad()
            loss = self.criterion(self.model(state_tensor), target_f)
            loss.backward()
            self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

def preprocess_observation(obs, state_size):
    if obs is None:
        return np.zeros(state_size)
    flattened = []
    if hasattr(obs, 'feature_vector'):
        flattened = obs.feature_vector
    else:
        flattened = np.zeros(state_size)
    
    flattened = np.nan_to_num(flattened)
    return np.pad(flattened, (0, max(0, state_size - len(flattened))), 'constant')[:state_size]

# ==========================================
# 3. Environment Execution & GIF Generation
# ==========================================
def main():
    num_agents = 2
    rail_generator = rail_from_manual_specifications_generator(specs)

    env = RailEnv(
        width=len(specs[0]),
        height=len(specs),
        rail_generator=rail_generator,
        schedule_generator=random_schedule_generator(),
        number_of_agents=num_agents,
        obs_builder_object=TreeObsForRailEnv(max_depth=2)
    )

    # Initialize RenderTool for saving visualization frames[cite: 1]
    env_renderer = RenderTool(env, gl="Pillow")

    state_size = 64
    action_size = 5
    agents = {i: DQNAgent(state_size, action_size) for i in range(num_agents)}
    num_episodes = 10

    for episode in range(num_episodes):
        obs, info = env.reset()
        env_renderer.reset()  # Reset renderer state per episode

        state_dict = {
            agent_id: preprocess_observation(obs[agent_id], state_size) 
            for agent_id in range(num_agents)
        }
        
        done = {"__all__": False}
        step = 0
        frames = []  # Store rendered frames for generating animated GIF

        while not done["__all__"] and step < 50:
            actions = {}
            for agent_id in range(num_agents):
                actions[agent_id] = agents[agent_id].act(state_dict[agent_id])

            next_obs, rewards, done, info = env.step(actions)

            # Render environment step and capture RGB frame image[cite: 1]
            env_renderer.render_env(show=False, frames=False, show_observations=False)
            curr_frame = env_renderer.get_image()
            if curr_frame is not None:
                frames.append(Image.fromarray(curr_frame))

            for agent_id in range(num_agents):
                next_state = preprocess_observation(next_obs[agent_id], state_size)
                reward = rewards.get(agent_id, 0)
                agent_done = done.get(agent_id, False)

                agents[agent_id].remember(
                    state_dict[agent_id], actions[agent_id], reward, next_state, agent_done
                )
                agents[agent_id].replay()
                state_dict[agent_id] = next_state

            step += 1

        # Save episode animation as a GIF file on the final episode
        if episode == num_episodes - 1 and len(frames) > 0:
            gif_filename = "nec_flatland_simulation.gif"
            frames[0].save(
                gif_filename,
                save_all=True,
                append_images=frames[1:],
                duration=200,  # 200ms per frame (~5 fps)
                loop=0
            )
            print(f"Saved simulation animation GIF to {gif_filename}")

if __name__ == "__main__":
    main()