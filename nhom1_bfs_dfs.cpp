// nhom1_bfs_dfs.cpp — Nhóm 1: Tìm kiếm mù (Uninformed Search)
// Thuật toán 1: BFS (Breadth-First Search)  — duyệt theo chiều rộng
// Thuật toán 2: DFS (Depth-First Search)    — duyệt theo chiều sâu
//
// Đặc điểm chung:
//   • Không dùng hàm heuristic để định hướng tìm kiếm
//   • Duyệt cây trạng thái dựa hoàn toàn vào cấu trúc duyệt
//   • Kém hiệu quả hơn Minimax vì không mô hình hóa đối thủ tối ưu
//
// Biên dịch: g++ -std=c++17 -O2 -o nhom1 nhom1_bfs_dfs.cpp
// Chạy:      ./nhom1

#include "game_base.h"
#include <queue>

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 1: BFS (Breadth-First Search)
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Dùng hàng đợi (queue) FIFO để duyệt cây trạng thái
//   • Khám phá tất cả nước đi ở độ sâu d trước khi sang d+1
//   • Đảm bảo tìm được trạng thái thắng ở độ sâu NHỎ NHẤT
//
// Áp dụng vào Cờ Caro:
//   Trạng thái gốc: bàn cờ hiện tại
//   Mở rộng:       đặt quân vào ô trống gần các quân có sẵn
//   Đánh giá lá:   hàm evaluate(board) — không dùng heuristic để chọn node
//
// Trạng thái bắt đầu:  Bàn cờ hiện tại, AI (X) chuẩn bị đi
// Trạng thái mục tiêu: AI có 4 quân liên tiếp trên bàn

struct BFSNode {
    Board board;        // Trạng thái bàn cờ tại node này
    Move  rootMove;     // Nước đi đầu tiên từ trạng thái gốc (nước ta chọn)
    int   curPlayer;    // Người chơi đến lượt tiếp theo
    int   depth;        // Độ sâu hiện tại trong cây
};

Move bfsAI(Board& board, int maxDepth = 2) {
    auto t0 = chrono::high_resolution_clock::now();
    int bfsNodes = 0;

    auto cands = getCandidates(board);

    // ── Bước 1: Kiểm tra thắng ngay (depth = 1) ──────────────────────
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        if (checkWin(nb, AI)) {
            logInfo("BFS", "Thắng ngay tại ("+to_string(r)+","+to_string(c)+")", GRN);
            return {r, c};
        }
    }
    // ── Bước 2: Chặn đối thủ thắng ngay (depth = 1) ─────────────────
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = HUM;
        if (checkWin(nb, HUM)) {
            logInfo("BFS", "Chặn đối thủ tại ("+to_string(r)+","+to_string(c)+")", YLW);
            return {r, c};
        }
    }

    // ── Bước 3: BFS khám phá cây trạng thái tới maxDepth ─────────────
    // Khởi tạo hàng đợi với tất cả nước đi của AI ở level đầu
    queue<BFSNode> q;
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        q.push({ nb, {r,c}, HUM, 1 });
    }

    // Lưu điểm tốt nhất cho mỗi nước gốc
    unordered_map<int, int> bestScore; // key = r*N+c
    for (auto [r,c] : cands) bestScore[r*N+c] = INT_MIN;

    while (!q.empty()) {
        BFSNode curr = q.front(); q.pop();
        bfsNodes++;

        int key = curr.rootMove.first*N + curr.rootMove.second;
        bool terminal = checkWin(curr.board,AI) || checkWin(curr.board,HUM) || isFull(curr.board);

        // ── Đến lá: đánh giá và ghi nhận ─────────────────────────────
        if (curr.depth >= maxDepth || terminal) {
            int sc = evaluate(curr.board);
            if (sc > bestScore[key]) bestScore[key] = sc;
            continue;
        }

        // ── Mở rộng: giới hạn 6 nhánh để tránh bùng nổ bộ nhớ ───────
        auto next = getCandidates(curr.board, 1);
        // Sắp xếp để BFS thăm nước tốt hơn trước (early termination hiệu quả hơn)
        sortCandidates(next, curr.board, curr.curPlayer);
        int lim = min((int)next.size(), 6);

        for (int i = 0; i < lim; i++) {
            auto [nr, nc] = next[i];
            Board nb = curr.board; nb[nr][nc] = curr.curPlayer;
            q.push({ nb, curr.rootMove, (curr.curPlayer==AI ? HUM : AI), curr.depth+1 });
        }
    }

    // ── Bước 4: Chọn nước gốc có điểm tốt nhất ───────────────────────
    Move best = cands[0];
    int  bSc  = INT_MIN;
    for (auto [r,c] : cands) {
        int sc = bestScore[r*N+c];
        if (sc > bSc) { bSc = sc; best = {r,c}; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("BFS", string("Nút duyệt: ")+YLW+to_string(bfsNodes)+RST
            +" | Thời gian: "+YLW+to_string((int)ms)+"ms"+RST
            +" | Chọn: ("+to_string(best.first)+","+to_string(best.second)+")", BLU);
    return best;
}

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 2: DFS (Depth-First Search)
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Dùng đệ quy (stack ẩn) để đi sâu theo từng nhánh
//   • Khám phá một nhánh đến hết độ sâu rồi mới quay lui (backtrack)
//   • Tìm thấy trạng thái thắng → trả về ngay (không cần duyệt hết)
//   • Ưu điểm: Ít tốn bộ nhớ (O(d)) so với BFS (O(b^d))
//   • Nhược điểm: Không đảm bảo tìm win ở độ sâu nhỏ nhất
//
// Áp dụng vào Cờ Caro:
//   Trạng thái gốc: bàn cờ hiện tại
//   Khám phá sâu:   đặt quân AI → đặt quân đối thủ → ... (tới maxDepth)
//   Cắt sớm:        khi tìm thấy trạng thái thắng, không cần duyệt tiếp

int dfsNodes = 0;

// DFS đệ quy — trả về điểm đánh giá tốt nhất từ nút này
int dfsSearch(Board& b, int depth, int curPlayer) {
    dfsNodes++;

    // Terminal states
    if (checkWin(b, AI))  return  1'000'000;
    if (checkWin(b, HUM)) return -1'000'000;
    if (depth == 0 || isFull(b)) return evaluate(b);

    auto moves = getCandidates(b, 1);
    // Sắp xếp để DFS ưu tiên nhánh "trông có vẻ tốt" đầu tiên
    sortCandidates(moves, b, curPlayer);
    int lim = min((int)moves.size(), 8);

    if (curPlayer == AI) {
        int best = INT_MIN;
        for (int i = 0; i < lim; i++) {
            auto [r,c] = moves[i];
            b[r][c] = AI;
            int sc = dfsSearch(b, depth-1, HUM);
            b[r][c] = NONE;
            best = max(best, sc);
            if (sc >= 1'000'000) break; // Cắt sớm: tìm thấy thắng chắc
        }
        return best;
    } else {
        int best = INT_MAX;
        for (int i = 0; i < lim; i++) {
            auto [r,c] = moves[i];
            b[r][c] = HUM;
            int sc = dfsSearch(b, depth-1, AI);
            b[r][c] = NONE;
            best = min(best, sc);
            if (sc <= -1'000'000) break; // Cắt sớm: tìm thấy thua chắc
        }
        return best;
    }
}

Move dfsAI(Board& b, int maxDepth = 3) {
    dfsNodes = 0;
    auto t0 = chrono::high_resolution_clock::now();

    auto cands = getCandidates(b);
    sortCandidates(cands, b, AI); // Move ordering: ưu tiên nước đi có vẻ tốt

    // Kiểm tra nhanh (depth = 1)
    for (auto [r,c] : cands) {
        Board nb = b; nb[r][c] = AI;
        if (checkWin(nb,AI)) return {r,c};
    }
    for (auto [r,c] : cands) {
        Board nb = b; nb[r][c] = HUM;
        if (checkWin(nb,HUM)) return {r,c};
    }

    Move best = cands[0];
    int bSc   = INT_MIN;

    // Duyệt DFS từng nước gốc, đi sâu maxDepth-1 tầng tiếp theo
    for (auto [r,c] : cands) {
        b[r][c] = AI;
        int sc = dfsSearch(b, maxDepth-1, HUM);
        b[r][c] = NONE;
        if (sc > bSc) { bSc = sc; best = {r,c}; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("DFS", string("Nút duyệt: ")+YLW+to_string(dfsNodes)+RST
            +" | Thời gian: "+YLW+to_string((int)ms)+"ms"+RST
            +" | Chọn: ("+to_string(best.first)+","+to_string(best.second)+")", CYN);
    return best;
}

// ════════════════════════════════════════════════════════
// MAIN — Game loop chọn BFS hoặc DFS
// ════════════════════════════════════════════════════════
int main() {
    cout << BOLD CYN
        "\n╔════════════════════════════════════════════════╗\n"
        "║  CỜ CARO AI — NHÓM 1: TÌM KIẾM MÙ            ║\n"
        "║  BFS (chiều rộng)  ·  DFS (chiều sâu)         ║\n"
        "║  Thắng: 4 liên tiếp  ·  Bàn: 15×15           ║\n"
        "╚════════════════════════════════════════════════╝\n" RST;

    cout << "\nChọn thuật toán:\n"
         << BLU  "  [1] BFS — Breadth-First Search (depth=2, queue)\n" RST
         << CYN  "  [2] DFS — Depth-First Search   (depth=3, đệ quy)\n" RST
         << "Lựa chọn (1/2): ";
    int c; cin >> c;

    if (c == 1)
        runGame("BFS  depth=2", [](Board& b) { return bfsAI(b, 2); });
    else
        runGame("DFS  depth=3", [](Board& b) { return dfsAI(b, 3); });

    return 0;
}
