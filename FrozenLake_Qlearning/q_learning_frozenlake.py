import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random

# --- 1. Ajan Sınıfı (The Brain) ---
class FrozenLakeAgent:
    def __init__(self, env, learning_rate=0.8, discount_factor=0.99,
                 epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01):
        self.env = env
        self.state_size = env.observation_space.n
        self.action_size = env.action_space.n
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        self.q_table = np.zeros((self.state_size, self.action_size))

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return self.env.action_space.sample()
        
        # Eğer tüm Q değerleri eşitse rastgele seç, değilse en iyisini seç
        if np.all(self.q_table[state, :] == self.q_table[state, 0]):
            return self.env.action_space.sample()
        else:
            return np.argmax(self.q_table[state, :])

    def learn(self, state, action, reward, next_state):
        old_value = self.q_table[state, action]
        next_max = np.max(self.q_table[next_state, :])
        
        new_value = old_value + self.lr * (reward + self.gamma * next_max - old_value)
        self.q_table[state, action] = new_value

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

# --- 2. Eğitim Yöneticisi ---
def run_training_session(is_slippery, episodes=5000):
    env = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=is_slippery, render_mode=None)
    
    lr = 0.8 if not is_slippery else 0.1
    decay = 0.999 if not is_slippery else 0.9995
    
    agent = FrozenLakeAgent(env, learning_rate=lr, discount_factor=0.99, epsilon_decay=decay)
    rewards_history = []
    
    print(f"\n>>> Eğitim Başlıyor: {'Kaygan (Slippery)' if is_slippery else 'Deterministik'}")
    
    for e in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.learn(state, action, reward, next_state)
            
            state = next_state
            total_reward += reward
            
        agent.decay_epsilon()
        rewards_history.append(total_reward)
        
        if (e+1) % 1000 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            print(f"Bölüm {e+1}/{episodes} - Son 100 ort. ödül: {avg_reward:.2f} - Epsilon: {agent.epsilon:.3f}")

    env.close()
    return agent, rewards_history

# --- 3. Görselleştirme Fonksiyonları ---

def plot_results(rewards_det, rewards_stoc):
    """Eğitim başarısını (ödül geçmişini) çizer."""
    window = 500
    def moving_average(data, window_size):
        return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

    plt.figure(figsize=(14, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(moving_average(rewards_det, window), color='green', label='Deterministik')
    plt.title("Deterministik Başarı Eğrisi")
    plt.xlabel("Bölüm")
    plt.ylabel("Ortalama Ödül")
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(moving_average(rewards_stoc, window), color='orange', label='Stokastik')
    plt.title("Stokastik Başarı Eğrisi")
    plt.xlabel("Bölüm")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def visualize_policy(agent, title):
    """Ajanın stratejisini (Oklar) ve Q değerlerini (Arka plan rengi) gösterir."""
    policy_grid = np.argmax(agent.q_table, axis=1).reshape(8, 8)
    arrows = {0: '←', 1: '↓', 2: '→', 3: '↑'}
    annot_arr = np.vectorize(arrows.get)(policy_grid)
    
    plt.figure(figsize=(6, 6))
    sns.heatmap(np.max(agent.q_table, axis=1).reshape(8, 8),
                annot=annot_arr, fmt='', cmap='Blues', cbar=False,
                linewidths=1, linecolor='black', square=True,
                annot_kws={"size": 15, "weight": "bold"})
    plt.title(f"{title} - Strateji (Oklar)", fontsize=14)
    plt.axis('off')
    plt.show()

def plot_state_values(agent, title):
    """
    YENİ: Sadece durum değerlerini (V(s)) ısı haritası olarak çizer.
    Parlak renkler (Sarı/Turuncu) = Yüksek Değer (İyi Durum).
    """
    plt.figure(figsize=(6, 6))
    # Her durum için en yüksek Q değerini al: V(s) = max_a Q(s,a)
    v_values = np.max(agent.q_table, axis=1).reshape(8, 8)
    
    # 'inferno' renk haritası: Siyah(Düşük) -> Turuncu -> Sarı(Yüksek/Parlak)
    sns.heatmap(v_values, annot=True, fmt=".2f", cmap='inferno', cbar=True,
                linewidths=1, linecolor='black', square=True)
    plt.title(f"{title} - Durum Değerleri (Parlak = İyi)", fontsize=14)
    plt.axis('off')
    plt.show()

# --- 4. Çalıştırma ---

# Senaryo 1: Deterministik
agent_det, history_det = run_training_session(is_slippery=False, episodes=5000)

# Senaryo 2: Stokastik (Daha zor olduğu için daha uzun eğitim)
agent_stoc, history_stoc = run_training_session(is_slippery=True, episodes=20000)

# --- Çizimler ---

# 1. Başarı Grafikleri
plot_results(history_det, history_stoc)

# 2. Deterministik Strateji (İSTEK 1)
visualize_policy(agent_det, "Deterministik")

# 3. Deterministik Durum Değerleri (İSTEK 2 - Parlak = İyi)
plot_state_values(agent_det, "Deterministik")

# 4. Stokastik Strateji (Mevcut olan)
visualize_policy(agent_stoc, "Stokastik")

# 5. Stokastik Durum Değerleri (İSTEK 3 - Parlak = İyi)
plot_state_values(agent_stoc, "Stokastik")
