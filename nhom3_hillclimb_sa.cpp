// nhom3_hillclimb_sa.cpp — Nhóm 3: Tìm kiếm cục bộ (Local Search)
// Thuật toán 1: Hill Climbing       — leo đỉnh tham lam
// Thuật toán 2: Simulated Annealing — mô phỏng luyện kim
//
// Đặc điểm chung:
//   • Không duyệt cây trạng thái — làm việc với TRẠNG THÁI HIỆN TẠI
//   • Cải thiện từng bước từ trạng thái hiện tại
//   • Phù hợp khi không gian trạng thái quá lớn để duyệt toàn bộ
//
// Biên dịch: g++ -std=c++17 -O2 -o nhom3 nhom3_hillclimb_sa.cpp
// Chạy:      ./nhom3

#include "game_base.h"

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 1: HILL CLIMBING
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Từ trạng thái hiện tại, xem xét tất cả "hàng xóm" (nước đi liền kề)
//   • Chuyển sang hàng xóm có evaluate() cao nhất
//   • Dừng khi không còn hàng xóm nào tốt hơn → "đỉnh cục bộ"
//   • Vấn đề: dễ bị kẹt tại cực trị cục bộ (local maximum)
//
// Áp dụng vào Cờ Caro:
//   Trạng thái:  bàn cờ hiện tại
//   Hàng xóm:   tất cả ô trống gần các quân đã đặt (radius=2)
//   Hàm leo:     evaluate(board sau khi đặt quân) — cao hơn = tốt hơn
//   Kết thúc:    không còn ô nào tốt hơn hiện tại → trả về nước tốt nhất tìm được

Move hillClimbingAI(const Board& board) {
    auto t0 = chrono::high_resolution_clock::now();
    int nodes = 0;

    auto cands = getCandidates(board);

    // Kiểm tra nhanh: thắng ngay / chặn thắng
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        if (checkWin(nb,AI)) {
            logInfo("HC", "Thắng ngay tại ("+to_string(r)+","+to_string(c)+")", GRN);
            return {r,c};
        }
    }
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = HUM;
        if (checkWin(nb,HUM)) {
            logInfo("HC", "Chặn đối thủ tại ("+to_string(r)+","+to_string(c)+")", YLW);
            return {r,c};
        }
    }

    int   curVal  = evaluate(board);        // Điểm trạng thái hiện tại
    Move  best    = cands[0];
    int   bestVal = INT_MIN;
    bool  improved = false;

    // Leo đỉnh: xem xét tất cả hàng xóm, chọn tốt nhất
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        nodes++;
        int val = evaluate(nb);
        if (val > bestVal) {
            bestVal = val;
            best    = {r, c};
            if (val > curVal) improved = true;
        }
    }

    if (!improved) {
        logInfo("HC", "Đạt cực trị cục bộ! (val="+to_string(bestVal)
                +" <= cur="+to_string(curVal)+") → Chọn nước tốt nhất hiện có.", YLW);
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("HC", string("Đánh giá ")+YLW+to_string(nodes)+RST+" hàng xóm"
            " | val="+YLW+to_string(bestVal)+RST
            +" | Chọn: ("+to_string(best.first)+","+to_string(best.second)
            +") | "+to_string((int)ms)+"ms", MAG);
    return best;
}

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 2: SIMULATED ANNEALING (SA)
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Giống Hill Climbing nhưng CHẤP NHẬN nước xấu hơn với xác suất P
//     P = e^(ΔE / T)    với ΔE = val_mới - val_hiện_tại < 0
//   • Nhiệt độ T giảm dần (làm lạnh) → P giảm → ít chấp nhận nước xấu hơn
//   • Giúp THOÁT KHỎI cực trị cục bộ mà Hill Climbing bị kẹt
//
// Tham số SA:
//   T_init   = 2000   — Nhiệt độ ban đầu (cao = chấp nhận nhiều nước xấu)
//   T_min    = 5.0    — Nhiệt độ dừng
//   cooling  = 0.97   — Hệ số làm lạnh: T_new = T * cooling mỗi vòng
//   iterations ≈ log(T_min/T_init)/log(cooling) ≈ 250 vòng
//
// Áp dụng vào Cờ Caro:
//   Trạng thái:   nước đi hiện tại (ô đang xét)
//   Hàng xóm:    ô ngẫu nhiên từ danh sách ứng viên
//   Chấp nhận:   luôn nếu tốt hơn; ngẫu nhiên với P nếu xấu hơn
//   Kết quả:     nước đi tốt nhất tìm được trong suốt quá trình

Move simulatedAnnealingAI(const Board& board) {
    auto t0 = chrono::high_resolution_clock::now();

    auto cands = getCandidates(board);

    // Kiểm tra nhanh
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        if (checkWin(nb,AI)) {
            logInfo("SA", "Thắng ngay!", GRN);
            return {r,c};
        }
    }
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = HUM;
        if (checkWin(nb,HUM)) {
            logInfo("SA", "Chặn đối thủ!", YLW);
            return {r,c};
        }
    }

    // ── Tham số SA ──────────────────────────────────────────
    double T       = 2000.0;  // Nhiệt độ ban đầu
    double T_min   = 5.0;     // Nhiệt độ dừng
    double cooling = 0.97;    // Hệ số làm lạnh
    // ────────────────────────────────────────────────────────

    mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());
    uniform_int_distribution<int> pickRnd(0, (int)cands.size()-1);
    uniform_real_distribution<double> prob(0.0, 1.0);

    // Trạng thái ban đầu: nước đi greedy tốt nhất
    Move current = cands[0];
    int  curVal  = INT_MIN;
    for (auto [r,c] : cands) {
        Board nb = board; nb[r][c] = AI;
        int v = evaluate(nb);
        if (v > curVal) { curVal = v; current = {r,c}; }
    }

    Move best    = current;
    int  bestVal = curVal;
    int  iter    = 0, accepted = 0;

    // ── Vòng lặp SA: làm lạnh từ T → T_min ─────────────────
    while (T > T_min) {
        // Chọn ngẫu nhiên một ứng viên (hàng xóm)
        auto [nr, nc] = cands[pickRnd(rng)];
        Board nb = board; nb[nr][nc] = AI;
        int newVal = evaluate(nb);

        int delta = newVal - curVal;  // ΔE

        if (delta > 0) {
            // Nước đi TỐT HƠN: chấp nhận ngay
            current = {nr, nc};
            curVal  = newVal;
            accepted++;
        } else {
            // Nước đi XẤU HƠN: chấp nhận với xác suất P = e^(ΔE/T)
            double P = exp((double)delta / T);
            if (prob(rng) < P) {
                current = {nr, nc};
                curVal  = newVal;
                accepted++;
            }
        }

        // Cập nhật trạng thái toàn cục tốt nhất
        if (curVal > bestVal) {
            bestVal = curVal;
            best    = current;
        }

        T *= cooling;  // Làm lạnh
        iter++;
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("SA", string("Vòng lặp: ")+YLW+to_string(iter)+RST
            +" | Chấp nhận: "+to_string(accepted)
            +" | val="+YLW+to_string(bestVal)+RST
            +" | T_cuối="+to_string((int)T)
            +" | "+to_string((int)ms)+"ms"
            +" | Chọn: ("+to_string(best.first)+","+to_string(best.second)+")", MAG);
    return best;
}

// ════════════════════════════════════════════════════════
// MAIN
// ════════════════════════════════════════════════════════
int main() {
    cout << BOLD MAG
        "\n╔═══════════════════════════════════════════════════════════╗\n"
        "║  CỜ CARO AI — NHÓM 3: TÌM KIẾM CỤC BỘ                   ║\n"
        "║  Hill Climbing (leo đỉnh)  ·  Simulated Annealing         ║\n"
        "║  Thắng: 4 liên tiếp  ·  Bàn: 15×15                       ║\n"
        "╚═══════════════════════════════════════════════════════════╝\n" RST;

    cout << "\nChọn thuật toán:\n"
         << MAG "  [1] Hill Climbing       — leo đỉnh, dừng khi cực trị cục bộ\n" RST
         << YLW "  [2] Simulated Annealing — mô phỏng luyện kim, thoát cực trị\n" RST
         << "Lựa chọn (1/2): ";
    int c; cin >> c;

    if (c == 1)
        runGame("Hill Climbing", [](Board& b) { return hillClimbingAI(b); });
    else
        runGame("Simulated Annealing", [](Board& b) { return simulatedAnnealingAI(b); });

    return 0;
}
