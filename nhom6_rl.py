#!/usr/bin/env python3
# nhom6_rl.py — Nhóm 6: Học tăng cường (Reinforcement Learning)
# Thuật toán 1: Q-Learning   — học bảng Q(s, a) qua kinh nghiệm
# Thuật toán 2: MCTS         — Monte Carlo Tree Search (UCB1)
#
# Chạy: python3 nhom6_rl.py
# Yêu cầu: Python 3.8+, không cần thư viện ngoài

import math, random, time, os
from copy import deepcopy
from collections import defaultdict

# ═══════════════════════════════════════════════
# ANSI COLORS
# ═══════════════════════════════════════════════
R  = "\033[91m"; G  = "\033[92m"; Y  = "\033[93m"
B  = "\033[94m"; M  = "\033[95m"; C  = "\033[96m"
BD = "\033[1m";  DM = "\033[2m";  RS = "\033[0m"
BG = "\033[42m"  # Background green

# ═══════════════════════════════════════════════
# HẰNG SỐ
# ═══════════════════════════════════════════════
N   = 15    # Kích thước bàn cờ
WIN = 4     # Số quân liên tiếp để thắng
AI  = 1     # Quân X
HUM = 2     # Quân O
NONE= 0

# 4 hướng: ngang, dọc, chéo phải, chéo trái
DIRS = [(0,1),(1,0),(1,1),(1,-1)]

# ═══════════════════════════════════════════════
# TIỆN ÍCH BÀN CỜ
# ═══════════════════════════════════════════════
def empty_board():
    return [[NONE]*N for _ in range(N)]

def in_bounds(r, c):
    return 0 <= r < N and 0 <= c < N

def check_win(board, player):
    """Kiểm tra player đã có WIN quân liên tiếp theo bất kỳ hướng nào chưa"""
    for r in range(N):
        for c in range(N):
            if board[r][c] != player:
                continue
            for dr, dc in DIRS:
                cnt, nr, nc = 1, r+dr, c+dc
                while in_bounds(nr,nc) and board[nr][nc] == player:
                    cnt += 1; nr += dr; nc += dc
                if cnt >= WIN:
                    return True
    return False

def is_full(board):
    return all(board[r][c] != NONE for r in range(N) for c in range(N))

def get_candidates(board, radius=2):
    """Ô trống trong bán kính 'radius' quanh quân đã đặt"""
    visited = set(); cands = []; has_any = False
    for r in range(N):
        for c in range(N):
            if board[r][c] == NONE: continue
            has_any = True
            for dr in range(-radius, radius+1):
                for dc in range(-radius, radius+1):
                    nr, nc = r+dr, c+dc
                    if in_bounds(nr,nc) and board[nr][nc]==NONE and (nr,nc) not in visited:
                        visited.add((nr,nc)); cands.append((nr,nc))
    if not has_any:
        cands.append((N//2, N//2))
    return cands

def score_window(board, r, c, dr, dc, player):
    """Điểm một cửa sổ WIN ô liên tiếp cho player"""
    opp = HUM if player == AI else AI
    p_cnt = 0
    for i in range(WIN):
        nr, nc = r+i*dr, c+i*dc
        if not in_bounds(nr,nc): return 0
        if board[nr][nc] == opp: return 0
        if board[nr][nc] == player: p_cnt += 1
    return [0, 1, 10, 1000, 100000][p_cnt]

def evaluate(board):
    """Điểm tổng từ góc nhìn AI"""
    if check_win(board, AI):  return  10_000_000
    if check_win(board, HUM): return -10_000_000
    score = 0
    for r in range(N):
        for c in range(N):
            for dr,dc in DIRS:
                score += score_window(board, r, c, dr, dc, AI)
                score -= 2*score_window(board, r, c, dr, dc, HUM)
    return score

def board_to_key(board):
    """Chuyển bàn cờ thành tuple để dùng làm key dict"""
    return tuple(board[r][c] for r in range(N) for c in range(N))

def print_board(board, last_r=-1, last_c=-1):
    print(f"\n{BD}   ", end="")
    for c in range(N): print(f"{c:2d} ", end="")
    print(RS + f"\n   +{'-'*N*3}+")
    for r in range(N):
        print(f"{BD}{r:2d}{RS}|", end="")
        for c in range(N):
            is_last = (r == last_r and c == last_c)
            pref = BG if is_last else ""
            if board[r][c] == AI:   print(f"{pref}{R}{BD} X {RS}", end="")
            elif board[r][c] == HUM: print(f"{pref}{B}{BD} O {RS}", end="")
            else:                   print(f"{DM} . {RS}", end="")
        print("|")
    print(f"   +{'-'*N*3}+\n")

# ════════════════════════════════════════════════════════
# THUẬT TOÁN 1: Q-LEARNING
# ════════════════════════════════════════════════════════
#
# Nguyên lý:
#   • Duy trì bảng Q[state][action] = giá trị kỳ vọng khi thực hiện action tại state
#   • Học qua từng episode (ván cờ):
#       Q(s,a) ← Q(s,a) + α × [r + γ × max Q(s',a') − Q(s,a)]
#     α = learning rate (0.3): mức độ cập nhật mỗi bước
#     γ = discount factor (0.9): trọng số phần thưởng tương lai
#     r = reward: +1 thắng, −1 thua, +0.1 tạo chuỗi 3
#   • Chính sách ε-greedy: xác suất ε chọn ngẫu nhiên (explore),
#                           1−ε chọn action tốt nhất (exploit)
#
# Vì state space 3^225 quá lớn, dùng feature-based Q:
#   Key = (board_hash, action) → giá trị Q gần đúng
#
# Trạng thái bắt đầu:  bàn cờ hiện tại (state s)
# Trạng thái mục tiêu: Q(s,a) hội tụ = chiến lược tối ưu
# Các bước học (1 episode):
#   1. Quan sát state s
#   2. Chọn action a (ε-greedy)
#   3. Nhận reward r, chuyển sang state s'
#   4. Cập nhật Q(s,a) theo công thức Bellman
#   5. Lặp đến khi game kết thúc

class QLearningAgent:
    def __init__(self, alpha=0.3, gamma=0.9, epsilon=0.3):
        self.alpha   = alpha    # Learning rate
        self.gamma   = gamma    # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.Q = defaultdict(float)  # Q-table: (state_key, action) → value
        self.wins = self.losses = self.draws = 0

    def get_reward(self, board, action, player):
        """Hàm phần thưởng"""
        r, c = action
        nb = deepcopy(board); nb[r][c] = player
        if check_win(nb, player): return 1.0          # Thắng
        if is_full(nb):           return 0.0          # Hòa
        opp = HUM if player == AI else AI
        opp_cands = get_candidates(nb, 1)
        for or_,oc in opp_cands:
            if nb[or_][oc] != NONE: continue
            nb2 = deepcopy(nb); nb2[or_][oc] = opp
            if check_win(nb2, opp): return -0.5       # Đối thủ có thể thắng ngay
        # Thưởng nhỏ nếu tạo chuỗi
        sc = score_window(nb, r, c, 0, 1, player)
        return min(0.1, sc / 10000.0)

    def choose_action(self, board, candidates, training=True):
        """ε-greedy: explore hoặc exploit"""
        if training and random.random() < self.epsilon:
            return random.choice(candidates)  # Explore: ngẫu nhiên
        # Exploit: chọn action có Q cao nhất
        state = board_to_key(board)
        best_a, best_q = None, float('-inf')
        for a in candidates:
            q = self.Q[(state, a)]
            if q > best_q:
                best_q = q; best_a = a
        return best_a if best_a else random.choice(candidates)

    def update(self, board, action, reward, next_board):
        """Cập nhật Q theo công thức Bellman"""
        state      = board_to_key(board)
        next_state = board_to_key(next_board)
        # max Q(s', a') cho state tiếp theo
        next_cands = get_candidates(next_board)
        max_q_next = max((self.Q[(next_state, a)] for a in next_cands), default=0.0)
        # Bellman update
        old_q = self.Q[(state, action)]
        self.Q[(state, action)] = old_q + self.alpha*(reward + self.gamma*max_q_next - old_q)

    def train(self, episodes=500):
        """Huấn luyện bằng tự chơi (self-play)"""
        print(f"{M}{BD}[Q-Learning] Bắt đầu huấn luyện {episodes} ván...{RS}")
        for ep in range(episodes):
            board = empty_board()
            player = AI
            history = []  # (board, action, player)
            while True:
                cands = get_candidates(board)
                if not cands: break
                action = self.choose_action(board, cands, training=True)
                history.append((deepcopy(board), action, player))
                board[action[0]][action[1]] = player
                if check_win(board, player):
                    # Cập nhật Q ngược từ cuối episode
                    for st_board, st_act, st_pl in reversed(history):
                        r = 1.0 if st_pl == player else -1.0
                        next_b = deepcopy(st_board); next_b[st_act[0]][st_act[1]] = st_pl
                        self.update(st_board, st_act, r, next_b)
                    if player == AI: self.wins += 1
                    else:           self.losses += 1
                    break
                if is_full(board):
                    for st_board, st_act, st_pl in reversed(history):
                        next_b = deepcopy(st_board); next_b[st_act[0]][st_act[1]] = st_pl
                        self.update(st_board, st_act, 0.0, next_b)
                    self.draws += 1
                    break
                player = HUM if player == AI else AI
            # Giảm epsilon (khai thác nhiều hơn khi đã học)
            self.epsilon = max(0.05, self.epsilon * 0.995)
            if (ep+1) % 100 == 0:
                print(f"  Episode {ep+1}/{episodes} | ε={self.epsilon:.3f} | "
                      f"W:{self.wins} L:{self.losses} D:{self.draws} | Q-entries:{len(self.Q)}")
        print(f"{G}{BD}[Q-Learning] Hoàn thành! Q-table: {len(self.Q)} entries{RS}\n")

    def get_move(self, board):
        """Lấy nước đi tốt nhất (exploit mode)"""
        t0 = time.time()
        cands = get_candidates(board)
        for r,c in cands:
            nb = deepcopy(board); nb[r][c] = AI
            if check_win(nb, AI): return r, c
        for r,c in cands:
            nb = deepcopy(board); nb[r][c] = HUM
            if check_win(nb, HUM): return r, c
        move = self.choose_action(board, cands, training=False)
        state = board_to_key(board)
        best_q = self.Q[(state, move)]
        print(f"{M}{BD}[Q-Learning]{RS} Q(s,best)={best_q:.4f} | {int((time.time()-t0)*1000)}ms")
        return move

# ════════════════════════════════════════════════════════
# THUẬT TOÁN 2: MCTS (Monte Carlo Tree Search)
# ════════════════════════════════════════════════════════
#
# Nguyên lý — 4 pha lặp lại nhiều lần:
#   1. SELECTION  : Từ gốc, dùng UCB1 chọn node con có potential cao nhất
#                   UCB1(n) = wins/visits + C×√(ln(parent.visits)/visits)
#                   C = √2: cân bằng khai thác (exploitation) vs khám phá (exploration)
#   2. EXPANSION  : Nếu node chưa phát triển hết → tạo node con mới
#   3. SIMULATION : Mô phỏng ván cờ random cho đến khi kết thúc (rollout)
#   4. BACKPROP   : Cập nhật wins/visits từ node hiện tại ngược về gốc
#
# Kết quả: Sau N lần lặp, chọn node con có nhiều lần THĂM nhất (ổn định nhất)
#
# Trạng thái bắt đầu:  Gốc = bàn cờ hiện tại
# Trạng thái mục tiêu: Node con có visits cao nhất → nước đi tốt nhất
# Thời gian: 1-2 giây / nước đi

class MCTSNode:
    __slots__ = ['board','player','move','parent','children','wins','visits','untried']
    def __init__(self, board, player, move=None, parent=None):
        self.board    = board     # Bàn cờ tại node này
        self.player   = player    # Người đi tiếp theo
        self.move     = move      # Nước đi dẫn đến node này
        self.parent   = parent
        self.children = []
        self.wins     = 0
        self.visits   = 0
        self.untried  = get_candidates(board, 1)  # Nước chưa thử
        random.shuffle(self.untried)

    def ucb1(self, C=math.sqrt(2)):
        if self.visits == 0: return float('inf')
        return self.wins/self.visits + C*math.sqrt(math.log(self.parent.visits)/self.visits)

    def is_terminal(self):
        return check_win(self.board, AI) or check_win(self.board, HUM) or is_full(self.board)

    def best_child(self):
        return max(self.children, key=lambda n: n.ucb1())

    def most_visited(self):
        return max(self.children, key=lambda n: n.visits)

def mcts_rollout(board, player):
    """Mô phỏng ván cờ random cho đến khi kết thúc"""
    b = deepcopy(board)
    cur = player
    for _ in range(N*N):
        cands = get_candidates(b, 1)
        if not cands: return 0  # Hòa
        # Ưu tiên thắng ngay trong rollout
        win_move = None
        for r,c in cands:
            if b[r][c] != NONE: continue
            b2 = deepcopy(b); b2[r][c] = cur
            if check_win(b2, cur): win_move = (r,c); break
        r,c = win_move if win_move else random.choice([(r,c) for r,c in cands if b[r][c]==NONE] or [(0,0)])
        b[r][c] = cur
        if check_win(b, cur): return 1 if cur == AI else -1
        if is_full(b):        return 0
        cur = HUM if cur == AI else AI
    return 0

def mcts_move(board, iterations=800):
    """MCTS: lấy nước đi tốt nhất sau 'iterations' lần mô phỏng"""
    t0 = time.time()
    root = MCTSNode(deepcopy(board), AI)

    for i in range(iterations):
        # ── 1. SELECTION ─────────────────────────────────────────────
        node = root
        while not node.is_terminal() and not node.untried and node.children:
            node = node.best_child()  # UCB1

        # ── 2. EXPANSION ─────────────────────────────────────────────
        if node.untried and not node.is_terminal():
            r, c = node.untried.pop()
            if node.board[r][c] == NONE:
                nb = deepcopy(node.board); nb[r][c] = node.player
                child = MCTSNode(nb, HUM if node.player==AI else AI, (r,c), node)
                node.children.append(child)
                node = child

        # ── 3. SIMULATION (Rollout) ───────────────────────────────────
        result = mcts_rollout(node.board, node.player)

        # ── 4. BACKPROPAGATION ────────────────────────────────────────
        n = node
        while n is not None:
            n.visits += 1
            if result == 1:   n.wins += 1       # AI thắng
            elif result == -1: n.wins -= 0.5    # AI thua (phạt)
            n = n.parent

    if not root.children:
        cands = get_candidates(board)
        return cands[0] if cands else (N//2, N//2)

    best = root.most_visited()
    ms = int((time.time()-t0)*1000)
    print(f"{C}{BD}[MCTS]{RS} Iterations: {BD}{iterations}{RS}"
          f" | Best: {BD}{best.move}{RS}"
          f" | visits={best.visits}, wins={best.wins:.0f}"
          f" | {ms}ms")
    return best.move

# ════════════════════════════════════════════════════════
# GAME LOOP
# ════════════════════════════════════════════════════════
def run_game(algo_name, ai_func):
    board = empty_board()
    print(f"\n{BD}{C}[ {algo_name} ] Cờ Caro 15×15 — Thắng: 4 liên tiếp{RS}")
    human_first = input("Bạn muốn đi trước? (1=Có / 0=Không): ").strip() == "1"
    human_turn = human_first
    last_r = last_c = -1; total = 0

    while True:
        print_board(board, last_r, last_c)
        if human_turn:
            print(f"{B}{BD}Lượt của bạn (O):{RS}")
            while True:
                try:
                    r, c = map(int, input("Nhập hàng cột (0-14): ").split())
                    if in_bounds(r,c) and board[r][c] == NONE:
                        board[r][c] = HUM; last_r,last_c = r,c; break
                    print(f"{R}Ô không hợp lệ!{RS}")
                except: print(f"{R}Nhập sai định dạng!{RS}")
        else:
            print(f"{R}{BD}Lượt AI (X) đang suy nghĩ...{RS}")
            r, c = ai_func(board)
            board[r][c] = AI; last_r,last_c = r,c
            print(f"{G}→ AI đặt tại ({r},{c}){RS}")

        total += 1
        winner = HUM if check_win(board, HUM) else (AI if check_win(board, AI) else 0)
        if winner:
            print_board(board, last_r, last_c)
            print(f"\n{BD}" + (f"{B}Bạn thắng!\n" if winner==HUM else f"{R}AI thắng!\n") + RS)
            break
        if is_full(board):
            print_board(board, last_r, last_c)
            print(f"{Y}{BD}Hòa!\n{RS}"); break
        human_turn = not human_turn

    print(f"{DM}Tổng nước đi: {total}{RS}")

# ════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(BD + M +
        "\n╔══════════════════════════════════════════════════════════╗\n"
        "║  CỜ CARO AI — NHÓM 6: HỌC TĂNG CƯỜNG                   ║\n"
        "║  Q-Learning (tự học qua ván cờ)  ·  MCTS (mô phỏng)    ║\n"
        "║  Thắng: 4 liên tiếp  ·  Bàn: 15×15                     ║\n"
        "╚══════════════════════════════════════════════════════════╝\n" + RS)

    print("Chọn thuật toán:")
    print(f"  {M}[1] Q-Learning (cần huấn luyện trước){RS}")
    print(f"  {C}[2] MCTS       (không cần huấn luyện){RS}")
    choice = input("Lựa chọn (1/2): ").strip()

    if choice == "1":
        ep = int(input("Số ván huấn luyện (500 khuyến nghị): ") or 500)
        agent = QLearningAgent(alpha=0.3, gamma=0.9, epsilon=0.3)
        agent.train(episodes=ep)
        run_game(f"Q-Learning ({ep} episodes)", agent.get_move)
    else:
        it = int(input("Số lần mô phỏng MCTS / nước đi (800 khuyến nghị): ") or 800)
        run_game(f"MCTS ({it} iterations)", lambda b: mcts_move(b, it))
