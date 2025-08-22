import numpy as np
import random
from collections import deque
import math
from game import Game
from neural_network import NeuralNetwork

class Agent:
    def __init__(self, neural_network, is_hunter, epsilon=0.9, min_epsilon=0.05, max_episodes=2000):
        self.nn = neural_network
        self.target_nn = NeuralNetwork(self.nn.layer_sizes, self.nn.dropout_rate)
        self.target_nn.weights = [w.copy() for w in self.nn.weights]
        self.target_nn.biases = [b.copy() for b in self.nn.biases]
        self.target_nn.bn_means = [m.copy() for m in self.nn.bn_means]
        self.target_nn.bn_vars = [v.copy() for v in self.nn.bn_vars]
        self.target_nn.bn_gamma = [g.copy() for g in self.nn.bn_gamma]
        self.target_nn.bn_beta = [b.copy() for b in self.nn.bn_beta]
        self.is_hunter = is_hunter
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.max_episodes = max_episodes
        self.gamma = 0.95
        self.replay_memory = deque(maxlen=30000)
        self.priorities = deque(maxlen=30000)
        self.last_actions = deque(maxlen=5 if is_hunter else 6)
        self.steps = 0
        self.total_reward = 0
        self.alpha = 0.6
        self.tau = 0.1  # For soft target network updates

    def save_model(self, filename):
        self.nn.save(filename)

    def load_model(self, filename):
        try:
            data = np.load(filename, allow_pickle=True).item()
            if data['layer_sizes'] == self.nn.layer_sizes:
                self.nn.weights = [w.copy() for w in data['weights']]
                self.nn.biases = [b.copy() for b in data['biases']]
                self.nn.bn_means = [m.copy() for m in data['bn_means']]
                self.nn.bn_vars = [v.copy() for v in data['bn_vars']]
                self.nn.bn_gamma = [g.copy() for g in data['bn_gamma']]
                self.nn.bn_beta = [b.copy() for b in data['bn_beta']]
                self.target_nn.weights = [w.copy() for w in data['weights']]
                self.target_nn.biases = [b.copy() for b in data['biases']]
                self.target_nn.bn_means = [m.copy() for m in data['bn_means']]
                self.target_nn.bn_vars = [v.copy() for v in data['bn_vars']]
                self.target_nn.bn_gamma = [g.copy() for g in data['bn_gamma']]
                self.target_nn.bn_beta = [b.copy() for b in data['bn_beta']]
                print(f"{'Hunter' if self.is_hunter else 'Prey'} - Loaded model from {filename}")
            else:
                print(f"Warning: Layer sizes mismatch in {filename}. Skipping load.")
        except FileNotFoundError:
            print(f"Warning: Model file {filename} not found. Using current weights.")
        except Exception as e:
            print(f"Error loading model {filename}: {e}")

    def get_action(self, state, episode):
        if episode < 500:
            self.epsilon = self.min_epsilon + (0.95 - self.min_epsilon) * math.exp(-episode / 200)
        else:
            self.epsilon = self.min_epsilon + (0.95 - self.min_epsilon) * math.exp(-(episode - 500) / 1000)
        if random.random() < self.epsilon:
            action = random.randint(0, 5)
        else:
            q_values = self.nn.predict(state)
            action = np.argmax(q_values)
        self.last_actions.append(action)
        return action

    def update_target_network(self):
        self.steps += 1
        # Soft update: blend main and target network parameters
        for i in range(len(self.nn.weights)):
            self.target_nn.weights[i] = (1 - self.tau) * self.target_nn.weights[i] + self.tau * self.nn.weights[i]
            self.target_nn.biases[i] = (1 - self.tau) * self.target_nn.biases[i] + self.tau * self.nn.biases[i]
            if i < len(self.nn.bn_means):
                self.target_nn.bn_means[i] = (1 - self.tau) * self.target_nn.bn_means[i] + self.tau * self.nn.bn_means[i]
                self.target_nn.bn_vars[i] = (1 - self.tau) * self.target_nn.bn_vars[i] + self.tau * self.nn.bn_vars[i]
                self.target_nn.bn_gamma[i] = (1 - self.tau) * self.target_nn.bn_gamma[i] + self.tau * self.nn.bn_gamma[i]
                self.target_nn.bn_beta[i] = (1 - self.tau) * self.target_nn.bn_beta[i] + self.tau * self.nn.bn_beta[i]

    def warm_up_memory(self, game, num_steps=1000):
        state = game.get_hunter_state(len(game.map_grid[0]), len(game.map_grid)) if self.is_hunter else game.get_prey_state(len(game.map_grid[0]), len(game.map_grid))
        for _ in range(num_steps):
            action = random.randint(0, 5)
            game.update()
            next_state = game.get_hunter_state(len(game.map_grid[0]), len(game.map_grid)) if self.is_hunter else game.get_prey_state(len(game.map_grid[0]), len(game.map_grid))
            reward = game.hunter_replay_memory[-1][2] if self.is_hunter else game.prey_replay_memory[-1][2]
            done = game.game_over
            self.replay_memory.append((state, action, reward, next_state, done))
            self.priorities.append(1.0)  # Initial priority
            state = next_state
            if done:
                game = Game(game.width, game.height, game.hunter_agent, game.prey_agent, level=game.level)
                state = game.get_hunter_state(len(game.map_grid[0]), len(game.map_grid)) if self.is_hunter else game.get_prey_state(len(game.map_grid[0]), len(game.map_grid))
        print(f"{'Hunter' if self.is_hunter else 'Prey'} - Warmed up replay memory with {num_steps} random steps")

    def train(self, batch_size=128, episode=1):
        if len(self.replay_memory) < batch_size:
            return
        priorities = np.array(self.priorities)
        if priorities.sum() == 0:
            probs = np.ones(len(self.replay_memory)) / len(self.replay_memory)
        else:
            probs = (priorities ** self.alpha) / (priorities ** self.alpha).sum()
        indices = np.random.choice(len(self.replay_memory), batch_size, p=probs)
        batch = [self.replay_memory[i] for i in indices]
        states = []
        targets = []
        lr = 0.0005 - (0.0004 * episode / self.max_episodes)
        for idx, (state, action, reward, next_state, done) in enumerate(batch):
            noisy_state = state + np.random.normal(0, 0.01, state.shape)
            noisy_next_state = next_state + np.random.normal(0, 0.01, next_state.shape)
            clipped_reward = np.clip(reward, -1, 1)
            self.total_reward += clipped_reward
            target = self.nn.predict(noisy_state)
            if done:
                target[action] = clipped_reward
            else:
                next_action = np.argmax(self.nn.predict(noisy_next_state))
                next_q_value = self.target_nn.predict(noisy_next_state)[next_action]
                target[action] = clipped_reward + self.gamma * next_q_value
            states.append(noisy_state)
            targets.append(target)
            td_error = abs(target[action] - self.nn.predict(noisy_state)[action]) + 1e-5
            self.priorities[idx] = td_error
        self.nn.train_batch(states, targets, learning_rate=lr)
        self.update_target_network()
        if self.steps % 100 == 0:
            print(f"{'Hunter' if self.is_hunter else 'Prey'} - Steps: {self.steps}, Total Reward: {self.total_reward:.2f}, Epsilon: {self.epsilon:.3f}, LR: {lr:.6f}")