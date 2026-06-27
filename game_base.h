// game_base.h — Cơ sở hạ tầng chung cho tất cả nhóm thuật toán
// Cờ Caro 15×15 · Thắng khi có 4 quân liên tiếp (ngang/dọc/chéo)
// Tất cả file nhóm đều #include "game_base.h"
#pragma once

#include <bits/stdc++.h>
using namespace std;

// ═══════════════════════════════════════════════
// ANSI COLORS
// ═══════════════════════════════════════════════
#define RST   "\033[0m"
#define BOLD  "\033[1m"
#define DIM   "\033[2m"
#define RED   "\033[91m"
#define GRN   "\033[92m"
#define YLW   "\033[93m"
#define BLU   "\033[94m"
#define MAG   "\033[95m"
#define CYN   "\033[96m"
#define WHT   "\033[97m"
#define BGRN  "\033[42m"   // Background green — highlight last move
#define BRED  "\033[41m"   // Background red

// ═══════════════════════════════════════════════
// HẰNG SỐ
// ═══════════════════════════════════════════════
constexpr int N    = 15;   // Kích thước bàn cờ
constexpr int WIN  = 4;    // Số quân liên tiếp để thắng
constexpr int NONE = 0;    // Ô trống
constexpr int AI   = 1;    // AI — quân X
constexpr int HUM  = 2;    // Người chơi — quân O

// 4 hướng: ngang →, dọc ↓, chéo phải ↘, chéo trái ↙
constexpr int DR[4] = { 0,  1,  1,  1 };
constexpr int DC[4] = { 1,  0,  1, -1 };

// ═══════════════════════════════════════════════
// TYPES
// ═══════════════════════════════════════════════
using Board = array<array<int,N>, N>;
using Move  = pair<int,int>;

// ═══════════════════════════════════════════════
// TIỆN ÍCH CƠ BẢN
// ═══════════════════════════════════════════════
inline bool inBounds(int r, int c) {
    return r >= 0 && r < N && c >= 0 && c < N;
}

inline Board emptyBoard() {
    Board b;
    for (auto& row : b) row.fill(NONE);
    return b;
}

// In bàn cờ với ANSI màu, làm nổi bật nước vừa đi
void printBoard(const Board& b, int lastR = -1, int lastC = -1) {
    cout << "\n" BOLD "    ";
    for (int c = 0; c < N; c++) printf("%2d ", c);
    cout << RST "\n   +" << string(N*3, '-') << "+\n";

    for (int r = 0; r < N; r++) {
        printf(BOLD "%2d " RST "|", r);
        for (int c = 0; c < N; c++) {
            bool isLast = (r == lastR && c == lastC);
            if      (b[r][c] == AI)  cout << (isLast ? BGRN : "") << RED BOLD " X " RST;
            else if (b[r][c] == HUM) cout << (isLast ? BGRN : "") << BLU BOLD " O " RST;
            else                     cout << DIM " . " RST;
        }
        cout << "|\n";
    }
    cout << "   +" << string(N*3, '-') << "+\n\n";
}

// ═══════════════════════════════════════════════
// KIỂM TRA TRẠNG THÁI
// ═══════════════════════════════════════════════

// Kiểm tra player đã có WIN quân liên tiếp theo bất kỳ hướng nào chưa
bool checkWin(const Board& b, int player) {
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            if (b[r][c] != player) continue;
            for (int d = 0; d < 4; d++) {
                int cnt = 1;
                int nr = r + DR[d], nc = c + DC[d];
                while (inBounds(nr, nc) && b[nr][nc] == player) {
                    cnt++; nr += DR[d]; nc += DC[d];
                }
                if (cnt >= WIN) return true;
            }
        }
    }
    return false;
}

// Kiểm tra bàn cờ đầy → hòa
bool isFull(const Board& b) {
    for (auto& row : b)
        for (int v : row)
            if (v == NONE) return false;
    return true;
}

// ═══════════════════════════════════════════════
// HÀM ĐÁNH GIÁ HEURISTIC
// ═══════════════════════════════════════════════

// Điểm cho một cửa sổ WIN ô liên tiếp bắt đầu tại (r,c) hướng (dr,dc)
// → 0 nếu bị đối thủ chặn; ngược lại theo số quân player trong cửa sổ
int scoreWindow(const Board& b, int r, int c, int dr, int dc, int player) {
    int opp = (player == AI) ? HUM : AI;
    int pCnt = 0;
    for (int i = 0; i < WIN; i++) {
        int nr = r + i*dr, nc = c + i*dc;
        if (!inBounds(nr, nc))    return 0;
        if (b[nr][nc] == opp)     return 0; // bị chặn
        if (b[nr][nc] == player)  pCnt++;
    }
    // Điểm theo cấp số nhân để ưu tiên chuỗi dài
    static const int S[] = { 0, 1, 10, 1000, 100000 };
    return S[pCnt];
}

// Đánh giá toàn bộ bàn cờ từ góc nhìn AI
// Dương = AI đang chiếm ưu, Âm = đối thủ chiếm ưu
int evaluate(const Board& b) {
    if (checkWin(b, AI))  return  10'000'000;
    if (checkWin(b, HUM)) return -10'000'000;
    int score = 0;
    for (int r = 0; r < N; r++)
        for (int c = 0; c < N; c++)
            for (int d = 0; d < 4; d++) {
                score += scoreWindow(b, r, c, DR[d], DC[d], AI);
                score -= 2 * scoreWindow(b, r, c, DR[d], DC[d], HUM);
            }
    return score;
}

// Điểm của nước đi đơn lẻ (không sửa bàn gốc)
int evalMove(const Board& b, int r, int c, int player) {
    Board nb = b; nb[r][c] = player;
    int sc = evaluate(nb);
    return (player == AI) ? sc : -sc;
}

// ═══════════════════════════════════════════════
// SINH NƯỚC ĐI ỨNG VIÊN
// ═══════════════════════════════════════════════

// Trả về danh sách ô trống trong bán kính 'radius' quanh các quân đã đặt
// Giảm không gian tìm kiếm từ 225 ô xuống ~20-50 ô
vector<Move> getCandidates(const Board& b, int radius = 2) {
    static bool vis[N][N];
    memset(vis, 0, sizeof(vis));
    vector<Move> cands;
    bool hasAny = false;

    for (int r = 0; r < N; r++)
        for (int c = 0; c < N; c++) {
            if (b[r][c] == NONE) continue;
            hasAny = true;
            for (int dr = -radius; dr <= radius; dr++)
                for (int dc = -radius; dc <= radius; dc++) {
                    int nr = r+dr, nc = c+dc;
                    if (inBounds(nr,nc) && b[nr][nc]==NONE && !vis[nr][nc]) {
                        vis[nr][nc] = true;
                        cands.push_back({nr, nc});
                    }
                }
        }

    if (!hasAny) cands.push_back({N/2, N/2}); // Nước đầu tiên: trung tâm
    return cands;
}

// Sắp xếp ứng viên theo điểm đánh giá giảm dần (move ordering)
// Giúp Alpha-Beta cắt nhiều nhánh hơn
void sortCandidates(vector<Move>& moves, const Board& b, int player) {
    sort(moves.begin(), moves.end(), [&](const Move& a, const Move& bm) {
        return evalMove(b, a.first, a.second, player) >
               evalMove(b, bm.first, bm.second, player);
    });
}

// ═══════════════════════════════════════════════
// TIỆN ÍCH GIAO DIỆN
// ═══════════════════════════════════════════════

// In thông báo có nhãn thuật toán và màu sắc
void logInfo(const string& algo, const string& msg, const char* color = CYN) {
    cout << color << BOLD "[" << algo << "] " << RST << msg << "\n";
}

// Nhập nước đi hợp lệ từ người dùng
Move getHumanMove(const Board& b) {
    int r, c;
    while (true) {
        cout << BLU BOLD "Nhập nước đi (hàng cột, 0-14): " RST;
        if (!(cin >> r >> c)) { cin.clear(); cin.ignore(100,'\n'); continue; }
        if (inBounds(r,c) && b[r][c] == NONE) return {r, c};
        cout << RED "Ô không hợp lệ! Thử lại.\n" RST;
    }
}

// Vòng lặp game dùng chung — nhận hàm AI làm tham số
void runGame(const string& name, function<Move(Board&)> aiFunc) {
    Board b = emptyBoard();
    cout << BOLD CYN "\n[ " << name << " ] Cờ Caro 15×15 — Thắng: 4 liên tiếp\n" RST;
    cout << "Bạn muốn đi trước? (1=Có / 0=Không): ";
    bool humanFirst; cin >> humanFirst;

    bool humanTurn = humanFirst;
    int lastR = -1, lastC = -1, totalMoves = 0;

    while (true) {
        printBoard(b, lastR, lastC);
        Move m;
        if (humanTurn) {
            cout << BLU BOLD "Lượt bạn (O):\n" RST;
            m = getHumanMove(b); b[m.first][m.second] = HUM;
        } else {
            cout << RED BOLD "Lượt AI (X) đang suy nghĩ...\n" RST;
            m = aiFunc(b); b[m.first][m.second] = AI;
            cout << GRN "→ AI đặt tại (" << m.first << "," << m.second << ")\n" RST;
        }
        lastR = m.first; lastC = m.second; totalMoves++;

        int winner = checkWin(b,HUM)?HUM : checkWin(b,AI)?AI : 0;
        if (winner) {
            printBoard(b, lastR, lastC);
            cout << BOLD << (winner==HUM ? BLU"Bạn thắng!\n" : RED"AI thắng!\n") << RST;
            break;
        }
        if (isFull(b)) { printBoard(b,lastR,lastC); cout << YLW BOLD "Hòa!\n" RST; break; }
        humanTurn = !humanTurn;
    }
    cout << DIM "Tổng nước đi: " << totalMoves << "\n" RST;
}
