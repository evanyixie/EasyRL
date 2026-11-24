"""两步决策：拿取立即得 1 分并终止，或等待到下一步得 3 分。

--credit 选择策略梯度估计的权重，不是选择不同模型：
return 使用从当前动作起的回报；immediate 仅使用即时奖励（对照反例）。
输出 expected_discounted_return 始终评估同一个折扣回报目标。
CPU、标准库；只有状态 0 存在可训练的决策。
"""
import argparse
import csv
import math
import random
from pathlib import Path


def environment_step(state, action, terminal_reward):
    """执行一次状态转移，返回：奖励、下一状态、是否终止。"""
    if state == 'state_0' and action == 'take':
        return 1.0, 'terminal', True
    if state == 'state_0' and action == 'wait':
        return 0.0, 'state_1', False
    if state == 'state_1' and action == 'collect':
        return terminal_reward, 'terminal', True
    raise ValueError(f'无效的状态/动作组合：{state}, {action}')


def sample_episode(wait_probability, rng, terminal_reward):
    """用当前固定策略执行一个完整回合，保留每次转移。"""
    episode = []
    state = 'state_0'
    terminated = False

    while not terminated:
        if state == 'state_0':
            # 只有这里存在可学习的动作选择。
            if rng.random() < wait_probability:
                action = 'wait'
            else:
                action = 'take'
        else:
            # state_1 只有一个动作，无需采样或训练。
            action = 'collect'

        reward, next_state, terminated = environment_step(
            state, action, terminal_reward
        )
        episode.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'terminated': terminated,
        })
        state = next_state

    return episode


def compute_returns(episode, gamma):
    """从实际奖励序列反向计算各时间步的折扣回报。"""
    returns = [0.0] * len(episode)
    return_to_go = 0.0
    for time_index in range(len(episode) - 1, -1, -1):
        reward = episode[time_index]['reward']
        return_to_go = reward + gamma * return_to_go
        returns[time_index] = return_to_go
    return returns


def select_gradient_weight(episode, returns, credit):
    """选择状态 0 的梯度权重，不改变已经执行完的回合。"""
    if credit == 'immediate':
        return episode[0]['reward']
    if credit == 'return':
        return returns[0]
    raise ValueError(f'未知梯度加权设置：{credit}')


def estimate_policy_gradient(episode, wait_probability, weight):
    """计算本回合对等待 logit 的梯度估计；state_1 没有可训练参数。"""
    first_action = episode[0]['action']
    if first_action == 'wait':
        wait_indicator = 1.0
    else:
        wait_indicator = 0.0
    return weight * (wait_indicator - wait_probability)


def train(steps=400, seed=42, credit='return', gamma=1.0, terminal=3.0):
    rng = random.Random(seed)
    wait_logit = 0.0  # 可训练参数；拿取的参考 logit 固定为 0。
    batch_size = 32
    learning_rate = 0.1
    rows = []

    for step in range(steps + 1):
        wait_probability = 1 / (1 + math.exp(-wait_logit))
        # 这是已知环境下的精确评估，不用这个值计算样本梯度。
        expected_return = (1 - wait_probability) + wait_probability * gamma * terminal
        rows.append((step, wait_probability, expected_return))
        if step == steps:
            break

        gradient_sum = 0.0
        for _ in range(batch_size):
            # 1. 执行完整回合，得到实际轨迹。
            episode = sample_episode(wait_probability, rng, terminal)
            # 2. 根据奖励序列计算回报。
            returns = compute_returns(episode, gamma)
            # 3. 选择即时奖励或回报作为状态 0 的梯度权重。
            weight = select_gradient_weight(episode, returns, credit)
            # 4. 估计这个回合对等待参数的梯度，再累加。
            sample_gradient = estimate_policy_gradient(episode, wait_probability, weight)
            gradient_sum += sample_gradient

        # 5. 批量平均后只更新一次参数；批内采样期间参数不变。
        batch_mean_gradient = gradient_sum / batch_size
        wait_logit += learning_rate * batch_mean_gradient

    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--credit', choices=['return', 'immediate'], default='return',
                    help='梯度权重：return=回报；immediate=即时奖励（忽略未来的对照反例）')
    ap.add_argument('--gamma', type=float, default=1.0, help='折扣因子，范围 [0, 1]，不是学习率')
    ap.add_argument('--terminal', type=float, default=3.0, help='等待后下一步获得的终止奖励，默认 3')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--out', default='06-实验产物/03-结果/delayed.csv')
    args = ap.parse_args()
    if not 0 <= args.gamma <= 1 or not math.isfinite(args.terminal) or args.steps < 1:
        ap.error('gamma must be in [0,1], terminal finite, steps positive')
    rows = train(args.steps, args.seed, args.credit, args.gamma, args.terminal)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'p_wait', 'expected_discounted_return'])
        writer.writerows(rows)
    for step, p, ret in rows:
        if step % 50 == 0 or step == args.steps:
            print(f'step={step} p_wait={p:.4f} expected_discounted_return={ret:.4f}')
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
