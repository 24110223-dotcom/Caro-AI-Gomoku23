// nhom4_minimax_alphabeta.cpp — Nhóm 4: Tìm kiếm đối kháng (Adversarial Search)
// Thuật toán 1: Minimax            — tìm kiếm cây trò chơi, depth=3
// Thuật toán 2: Alpha-Beta Pruning — Minimax + cắt nhánh, depth=5
//
// Đây là nhóm PHỤC VỤ TỐT NHẤT cho bài toán Cờ Caro vì:
//   • Mô hình hóa chính xác cả 2 người chơi (MAX và MIN)
//   • Alpha-Beta cắt những nhánh không ảnh hưởng đến kết quả
//   • Độ sâu tìm kiếm sâu hơn với cùng thời gian
//
// Biên dịch: g++ -std=c++17 -O2 -o nhom4 nhom4_minimax_alphabeta.cpp
// Chạy:      ./nhom4

#include "game_base.h"

// ═══════════════════════════════════════════════════════
// BIẾN ĐẾM NODE (dùng để so sánh 2 thuật toán)
// ═══════════════════════════════════════════════════════
int mmNodes = 0;   // Minimax nodes
int abNodes = 0;   // Alpha-Beta nodes

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 1: MINIMAX
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Xây dựng cây trò chơi đến độ sâu d
//   • AI  (MAX): chọn nước có ĐIỂM CAO NHẤT  → tối đa hóa lợi ích
//   • Đối thủ (MIN): chọn nước có ĐIỂM THẤP NHẤT → tối thiểu hóa lợi ích AI
//   • Tại lá: tính evaluate(board) từ góc nhìn AI
//
// Trạng thái bắt đầu:  Bàn cờ hiện tại, AI đến lượt (isMax=true)
// Trạng thái mục tiêu: Bàn có 4 liên tiếp cho AI (checkWin=true)
// Các bước:
//   1. Kiểm tra terminal (thắng/thua/hòa/depth=0) → trả về điểm
//   2. Nếu MAX: duyệt tất cả nước AI, trả về MAX(điểm con)
//   3. Nếu MIN: duyệt tất cả nước đối thủ, trả về MIN(điểm con)
//   4. Chọn nước gốc cho kết quả MAX tốt nhất

int minimax(Board& b, int depth, bool isMax) {
    mmNodes++;

    // ── Terminal states ───────────────────────────────────────────────
    if (checkWin(b, AI))  return  1'000'000 + depth;  // Win sớm → thưởng depth
    if (checkWin(b, HUM)) return -1'000'000 - depth;  // Lose muộn → phạt ít hơn
    if (depth == 0 || isFull(b)) return evaluate(b);  // Đánh giá heuristic

    auto moves = getCandidates(b);

    if (isMax) {
        // ── MAX: lượt AI — tối đa hóa điểm ────────────────────────
        int best = INT_MIN;
        for (auto [r, c] : moves) {
            b[r][c] = AI;
            best = max(best, minimax(b, depth - 1, false));
            b[r][c] = NONE;
        }
        return best;
    } else {
        // ── MIN: lượt đối thủ — tối thiểu hóa điểm ────────────────
        int best = INT_MAX;
        for (auto [r, c] : moves) {
            b[r][c] = HUM;
            best = min(best, minimax(b, depth - 1, true));
            b[r][c] = NONE;
        }
        return best;
    }
}

Move minimaxMove(Board& b, int depth = 3) {
    mmNodes = 0;
    auto t0 = chrono::high_resolution_clock::now();
    auto cands = getCandidates(b);

    // Move ordering: thăm nước đi có vẻ tốt trước → cắt sớm hơn
    sortCandidates(cands, b, AI);

    logInfo("Minimax", "Đang tìm (depth="+to_string(depth)
            +", ứng viên="+to_string(cands.size())+")...", MAG);

    Move best = cands[0];
    int  bSc  = INT_MIN;

    for (auto [r, c] : cands) {
        b[r][c] = AI;
        int sc = minimax(b, depth - 1, false);
        b[r][c] = NONE;
        if (sc > bSc) { bSc = sc; best = {r, c}; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("Minimax",
            string("Nút duyệt: ")+YLW+to_string(mmNodes)+RST+
            " | Thời gian: "+YLW+to_string((int)ms)+"ms"+RST+
            " | score="+to_string(bSc)+
            " | Chọn: ("+to_string(best.first)+","+to_string(best.second)+")", MAG);
    return best;
}

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 2: ALPHA-BETA PRUNING
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Giống Minimax nhưng duy trì 2 giá trị:
//     α (alpha): điểm tốt nhất MAX đã ĐẢM BẢO được (ban đầu = -∞)
//     β (beta):  điểm tốt nhất MIN đã ĐẢM BẢO được (ban đầu = +∞)
//   • Beta cutoff  (tại nút MAX): nếu score ≥ β → MIN sẽ không chọn nhánh này
//                                  → cắt toàn bộ nhánh con còn lại
//   • Alpha cutoff (tại nút MIN): nếu score ≤ α → MAX sẽ không chọn nhánh này
//                                  → cắt toàn bộ nhánh con còn lại
//
// Độ phức tạp:
//   Minimax:      O(b^d)       b=branching, d=depth  ~30^3 = 27,000 node
//   Alpha-Beta:   O(b^(d/2))  hiệu quả nhất        ~30^2.5 ≈ 5,000 node
//   → Với cùng thời gian, Alpha-Beta đi sâu hơn ~gấp đôi
//
// Ví dụ cắt nhánh Beta (tại MAX node):
//   α=5, β=+∞ → đang xét nút có score=3 < α → không cần xét thêm

int alphaBeta(Board& b, int depth, int alpha, int beta, bool isMax) {
    abNodes++;

    if (checkWin(b, AI))  return  1'000'000 + depth;
    if (checkWin(b, HUM)) return -1'000'000 - depth;
    if (depth == 0 || isFull(b)) return evaluate(b);

    auto moves = getCandidates(b);

    if (isMax) {
        // ── MAX: lượt AI ─────────────────────────────────────────────
        int best = INT_MIN;
        for (auto [r, c] : moves) {
            b[r][c] = AI;
            int sc = alphaBeta(b, depth - 1, alpha, beta, false);
            b[r][c] = NONE;

            best  = max(best, sc);
            alpha = max(alpha, best);

            // ── Beta cutoff ──────────────────────────────────────────
            // alpha >= beta: MIN đã có lựa chọn tốt hơn ở nơi khác
            // → Không cần xét thêm nhánh nào nữa
            if (alpha >= beta) break;  // CẮT NHÁNH
        }
        return best;

    } else {
        // ── MIN: lượt đối thủ ────────────────────────────────────────
        int best = INT_MAX;
        for (auto [r, c] : moves) {
            b[r][c] = HUM;
            int sc = alphaBeta(b, depth - 1, alpha, beta, true);
            b[r][c] = NONE;

            best = min(best, sc);
            beta = min(beta, best);

            // ── Alpha cutoff ─────────────────────────────────────────
            // beta <= alpha: MAX đã có lựa chọn tốt hơn ở nơi khác
            // → Không cần xét thêm nhánh nào nữa
            if (beta <= alpha) break;  // CẮT NHÁNH
        }
        return best;
    }
}

Move alphaBetaMove(Board& b, int depth = 5) {
    abNodes = 0;
    auto t0 = chrono::high_resolution_clock::now();
    auto cands = getCandidates(b);

    // Move ordering CỰC QUAN TRỌNG với Alpha-Beta:
    // Nếu xét nước tốt nhất trước → nhiều cutoff hơn → nhanh hơn nhiều
    sortCandidates(cands, b, AI);

    logInfo("Alpha-Beta", "Đang tìm (depth="+to_string(depth)
            +", ứng viên="+to_string(cands.size())+")...", CYN);

    Move best = cands[0];
    int  bSc  = INT_MIN;

    for (auto [r, c] : cands) {
        b[r][c] = AI;
        int sc = alphaBeta(b, depth - 1, INT_MIN, INT_MAX, false);
        b[r][c] = NONE;
        if (sc > bSc) { bSc = sc; best = {r, c}; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();

    // Tính tỉ lệ cắt nhánh (so sánh với mmNodes nếu đã chạy Minimax)
    string cutInfo = mmNodes > 0
        ? " | Cắt: ~"+to_string((int)(100.0*(1.0-(double)abNodes/mmNodes)))+"%"
        : "";

    logInfo("Alpha-Beta",
            string("Nút duyệt: ")+YLW+to_string(abNodes)+RST+
            " | Thời gian: "+YLW+to_string((int)ms)+"ms"+RST+
            cutInfo+
            " | score="+to_string(bSc)+
            " | Chọn: ("+to_string(best.first)+","+to_string(best.second)+")", CYN);
    return best;
}

// ════════════════════════════════════════════════════════
// CHẾ ĐỘ DEMO: So sánh Minimax vs Alpha-Beta
// ════════════════════════════════════════════════════════
void demoCompare(Board& b) {
    cout << "\n" YLW BOLD "=== SO SÁNH MINIMAX (depth=3) vs ALPHA-BETA (depth=3) ===\n" RST;

    // Chạy Minimax depth=3
    Board b1 = b;
    cout << "\n";
    Move mMove = minimaxMove(b1, 3);

    // Chạy Alpha-Beta cùng depth=3 để so sánh node count
    Board b2 = b;
    Move aMove = alphaBetaMove(b2, 3);

    cout << "\n" BOLD "Kết quả:\n" RST;
    cout << MAG "  Minimax   : " << mmNodes << " nodes → ("
         << mMove.first  << "," << mMove.second  << ")\n" RST;
    cout << CYN "  Alpha-Beta: " << abNodes << " nodes → ("
         << aMove.first  << "," << aMove.second  << ")\n" RST;

    if (mmNodes > 0) {
        double ratio = (double)abNodes / mmNodes * 100.0;
        cout << GRN BOLD "  Alpha-Beta chỉ duyệt " << (int)ratio
             << "% số node của Minimax!\n" RST;
    }
}

// ════════════════════════════════════════════════════════
// MAIN
// ════════════════════════════════════════════════════════
int main() {
    cout << BOLD CYN
        "\n╔══════════════════════════════════════════════════════════╗\n"
        "║  CỜ CARO AI — NHÓM 4: TÌM KIẾM ĐỐI KHÁNG              ║\n"
        "║  Minimax (depth=3)  ·  Alpha-Beta Pruning (depth=5)     ║\n"
        "║  Thắng: 4 liên tiếp  ·  Bàn: 15×15                     ║\n"
        "╚══════════════════════════════════════════════════════════╝\n" RST;

    cout << "\nChọn chế độ:\n"
         << MAG "  [1] Minimax        (depth=3, không cắt nhánh)\n"     RST
         << CYN "  [2] Alpha-Beta     (depth=5, có cắt nhánh α-β)\n"    RST
         << YLW "  [3] So sánh demo  (Minimax vs Alpha-Beta depth=3)\n" RST
         << "Lựa chọn (1/2/3): ";
    int c; cin >> c;

    if (c == 1)
        runGame("Minimax   depth=3", [](Board& b){ return minimaxMove(b, 3); });
    else if (c == 2)
        runGame("AlphaBeta depth=5", [](Board& b){ return alphaBetaMove(b, 5); });
    else {
        Board b = emptyBoard();
        // Đặt vài quân mẫu để demo
        b[7][7] = AI; b[7][8] = HUM; b[8][7] = AI;
        cout << "\nBàn mẫu:\n"; printBoard(b);
        demoCompare(b);
    }

    return 0;
}
