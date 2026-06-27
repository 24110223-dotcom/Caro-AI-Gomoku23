// nhom2_astar_greedy.cpp — Nhóm 2: Tìm kiếm có thông tin (Informed Search)
// Thuật toán 1: Greedy Best-First Search — chỉ dùng h(n)
// Thuật toán 2: A* Search                — dùng f(n) = g(n) + h(n)
//
// Khác nhóm 1 ở chỗ: dùng hàm HEURISTIC để định hướng tìm kiếm
//   h(n) = evaluate(board) = điểm đánh giá thế cờ
//
// Biên dịch: g++ -std=c++17 -O2 -o nhom2 nhom2_astar_greedy.cpp
// Chạy:      ./nhom2

#include "game_base.h"

// ════════════════════════════════════════════════════════
// HÀM HEURISTIC h(n)
// ════════════════════════════════════════════════════════
// Đánh giá thế cờ: trả về điểm dương nếu AI đang tốt
// Tính điểm dựa trên chuỗi quân chưa bị chặn:
//   • 1 quân mở:   +1      • 2 quân mở: +10
//   • 3 quân mở:  +1000    • 4 quân:    +100000 (thắng)
//   • Đối thủ: trọng số × 2 (ưu tiên phòng hơn tấn công)

int h(const Board& b) {
    return evaluate(b); // Dùng hàm evaluate từ game_base.h
}

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 1: GREEDY BEST-FIRST SEARCH
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Luôn chọn nước đi có h(n) cao nhất ngay lập tức
//   • f(n) = h(n)  —  KHÔNG tính chi phí g(n) đã đi
//   • Tham lam: chỉ nhìn 1 bước, không nhìn dài hạn
//
// Ưu điểm:  Rất nhanh — O(b) với b = branching factor
// Nhược điểm: Dễ rơi vào "bẫy cục bộ", không tối ưu
//
// Trạng thái bắt đầu: bàn cờ hiện tại
// Trạng thái mục tiêu: nước đi tối đa hóa h(n_kế_tiếp)
// Các bước:
//   1. Sinh tất cả ứng viên
//   2. Với mỗi ứng viên: tính h(n) sau khi đặt quân
//   3. Chọn ứng viên có h(n) lớn nhất

Move greedyAI(const Board& board) {
    auto t0 = chrono::high_resolution_clock::now();
    int nodes = 0;

    auto cands = getCandidates(board);

    // Kiểm tra nhanh (1-ply)
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        if (checkWin(nb, AI)) {
            logInfo("Greedy", "Thắng ngay tại ("+to_string(r)+","+to_string(c)+")", GRN);
            return {r, c};
        }
    }
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = HUM;
        if (checkWin(nb, HUM)) {
            logInfo("Greedy", "Chặn đối thủ tại ("+to_string(r)+","+to_string(c)+")", YLW);
            return {r, c};
        }
    }

    // Greedy: chọn nước có h(n) cao nhất — tham lam 1-ply
    Move best = cands[0];
    int  bH   = INT_MIN;

    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        nodes++;
        int hn = h(nb);
        if (hn > bH) { bH = hn; best = {r,c}; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("Greedy", string("Đánh giá ")+YLW+to_string(nodes)+RST+" nút"
            " | h(best)="+YLW+to_string(bH)+RST
            +" | Chọn: ("+to_string(best.first)+","+to_string(best.second)
            +") | "+to_string((int)ms)+"ms", GRN);
    return best;
}

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 2: A* SEARCH
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • f(n) = g(n) + h(n)
//     g(n) = số nước đã đi từ trạng thái ban đầu (chi phí thực)
//     h(n) = đánh giá thế cờ (chi phí ước lượng đến đích)
//   • Dùng priority_queue (max-heap theo f) để luôn mở rộng nút tốt nhất
//   • Tốt hơn Greedy vì tính cả chi phí đã đi, không chỉ tham lam
//
// Điểm khác Minimax: A* không mô hình hóa đối thủ tối ưu
//   → A* tìm đường đến WIN cho AI, giả định đối thủ trung bình
//
// Trạng thái bắt đầu: bàn cờ hiện tại
// Trạng thái mục tiêu: bàn có 4 liên tiếp cho AI
// Hàm chi phí:        f(n) = g(n) + h(n)
// Các bước:
//   1. Thêm tất cả nước AI vào priority queue
//   2. Pop node có f(n) cao nhất
//   3. Nếu terminal → ghi nhận điểm
//   4. Nếu chưa terminal → mở rộng các nước tiếp theo

struct AStarNode {
    Board board;
    Move  rootMove;
    int   curPlayer;
    int   g;    // Chi phí thực: số nước đã đi
    int   fn;   // f(n) = g(n) + h(n): ưu tiên

    bool operator<(const AStarNode& o) const {
        return fn < o.fn; // max-heap: fn cao hơn = ưu tiên cao hơn
    }
};

Move astarAI(const Board& board, int maxDepth = 3) {
    auto t0 = chrono::high_resolution_clock::now();
    int nodes = 0;

    auto cands = getCandidates(board);

    // Kiểm tra nhanh
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        if (checkWin(nb,AI)) return {r,c};
    }
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = HUM;
        if (checkWin(nb,HUM)) return {r,c};
    }

    // Khởi tạo priority queue với tất cả nước AI (g=1)
    priority_queue<AStarNode> pq;
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        int hn = h(nb);
        pq.push({ nb, {r,c}, HUM, 1, 1 + hn });
    }

    // Điểm tốt nhất cho mỗi nước gốc
    map<Move, int> bestScore;
    for (auto mv : cands) bestScore[mv] = INT_MIN;

    const int MAX_NODES = 6000; // Giới hạn để không quá chậm

    while (!pq.empty() && nodes < MAX_NODES) {
        AStarNode curr = pq.top(); pq.pop();
        nodes++;

        bool terminal = checkWin(curr.board,AI) || checkWin(curr.board,HUM) || isFull(curr.board);

        // Đến lá: ghi nhận điểm cho nước gốc
        if (curr.g >= maxDepth || terminal) {
            int sc = evaluate(curr.board);
            if (sc > bestScore[curr.rootMove]) bestScore[curr.rootMove] = sc;
            continue;
        }

        // Mở rộng: thêm các nước tiếp theo vào queue
        auto next = getCandidates(curr.board, 1);
        int lim = min((int)next.size(), 6);
        for (int i = 0; i < lim; i++) {
            auto [nr, nc] = next[i];
            Board nb = curr.board; nb[nr][nc] = curr.curPlayer;
            int g2 = curr.g + 1;
            int hn = h(nb);
            // Nếu đến lượt đối thủ, h âm (đối thủ tốt = AI xấu)
            int fn = g2 + (curr.curPlayer == AI ? hn : -hn);
            pq.push({ nb, curr.rootMove, (curr.curPlayer==AI?HUM:AI), g2, fn });
        }
    }

    // Chọn nước gốc tốt nhất
    Move best = cands[0];
    int  bSc  = INT_MIN;
    for (auto& [mv, sc] : bestScore) {
        if (sc > bSc) { bSc = sc; best = mv; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("A*", string("Nút duyệt: ")+YLW+to_string(nodes)+RST
            +" | Thời gian: "+YLW+to_string((int)ms)+"ms"+RST
            +" | f(best)="+YLW+to_string(bSc)+RST
            +" | Chọn: ("+to_string(best.first)+","+to_string(best.second)+")", GRN);
    return best;
}

// ════════════════════════════════════════════════════════
// MAIN
// ════════════════════════════════════════════════════════
int main() {
    cout << BOLD GRN
        "\n╔════════════════════════════════════════════════════════╗\n"
        "║  CỜ CARO AI — NHÓM 2: TÌM KIẾM CÓ THÔNG TIN         ║\n"
        "║  Greedy BFS  ·  A* Search                             ║\n"
        "║  Thắng: 4 liên tiếp  ·  Bàn: 15×15                   ║\n"
        "╚════════════════════════════════════════════════════════╝\n" RST;

    cout << "\nChọn thuật toán:\n"
         << GRN "  [1] Greedy BFS — chỉ dùng h(n), 1-ply nhanh\n" RST
         << YLW "  [2] A* Search  — f(n)=g(n)+h(n), depth=3\n"  RST
         << "Lựa chọn (1/2): ";
    int c; cin >> c;

    if (c == 1)
        runGame("Greedy BFS", [](Board& b) { return greedyAI(b); });
    else
        runGame("A*  depth=3", [](Board& b) { return astarAI(b, 3); });

    return 0;
}
