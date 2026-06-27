// nhom5_csp_fc.cpp — Nhóm 5: Bài toán thỏa ràng buộc (CSP)
// Thuật toán 1: Backtracking CSP     — thử từng giá trị, quay lui khi vi phạm
// Thuật toán 2: Forward Checking     — kiểm tra ràng buộc trước khi gán
//
// Công thức hóa CSP cho Cờ Caro:
//   Variables:   X = { x_1, x_2, ..., x_k } = k ô sẽ được AI đặt quân
//                (xét k = 1 vì mỗi lượt chỉ đặt 1 quân)
//   Domains:     D_i = { (r,c) | ô (r,c) còn trống và gần quân đã đặt }
//   Constraints: C1: Không để đối thủ có 4 liên tiếp sau khi AI đặt
//                C2: Nước đi phải có ít nhất 1 hướng tự do (open direction)
//                C3: Ưu tiên nước tạo chuỗi dài nhất cho AI
//
// Biên dịch: g++ -std=c++17 -O2 -o nhom5 nhom5_csp_fc.cpp
// Chạy:      ./nhom5

#include "game_base.h"

// ════════════════════════════════════════════════════════
// CẤU TRÚC CSP
// ════════════════════════════════════════════════════════

// Kiểm tra ràng buộc C1: nước (r,c) cho AI có vi phạm không?
// Vi phạm nếu sau khi đặt, đối thủ có thể thắng ngay nước tiếp theo
bool checkC1(const Board& b, int r, int c) {
    // C1: Sau khi AI đặt (r,c), đối thủ không thể thắng ngay
    Board nb = b; nb[r][c] = AI;
    auto oppMoves = getCandidates(nb, 1);
    for (auto [or_, oc] : oppMoves) {
        if (nb[or_][oc] != NONE) continue;
        Board nb2 = nb; nb2[or_][oc] = HUM;
        if (checkWin(nb2, HUM)) return false; // Vi phạm: đối thủ thắng ngay
    }
    return true; // Hợp lệ
}

// Kiểm tra ràng buộc C2: ô (r,c) có ít nhất 1 hướng chưa bị chặn hoàn toàn
bool checkC2(const Board& b, int r, int c) {
    int opp = HUM;
    for (int d = 0; d < 4; d++) {
        // Kiểm tra hướng d có thể tạo chuỗi 4 không
        int cnt = 1; // Ô (r,c) bản thân
        bool blocked = false;

        // Đếm về phía trước
        int nr = r+DR[d], nc = c+DC[d];
        while (inBounds(nr,nc) && b[nr][nc] != opp) {
            cnt++; nr += DR[d]; nc += DC[d];
        }
        // Đếm về phía sau
        nr = r-DR[d]; nc = c-DC[d];
        while (inBounds(nr,nc) && b[nr][nc] != opp) {
            cnt++; nr -= DR[d]; nc -= DC[d];
        }

        if (cnt >= WIN) return true; // Hướng này vẫn có thể tạo WIN
    }
    return false; // Không hướng nào có thể tạo WIN → vi phạm C2
}

// Hàm kiểm tra TẤT CẢ ràng buộc cho nước (r,c)
bool isConsistent(const Board& b, int r, int c) {
    if (!inBounds(r,c) || b[r][c] != NONE) return false;
    // C2: ô này phải có khả năng tạo chuỗi
    if (!checkC2(b, r, c)) return false;
    return true; // C1 kiểm tra riêng trong Forward Checking
}

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 1: BACKTRACKING CSP
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Duyệt từng giá trị trong domain D_i = {ô trống hợp lệ}
//   • Gán giá trị cho biến X_i (đặt quân vào ô đó)
//   • Kiểm tra ràng buộc C1, C2
//   • Nếu vi phạm → bỏ qua (prune), thử giá trị khác
//   • Nếu hợp lệ → chọn nước đi có điểm evaluate cao nhất
//
// Trạng thái bắt đầu:  Domain = tất cả ô trống gần quân hiện có
// Trạng thái mục tiêu: Tìm (r,c) thỏa tất cả ràng buộc và maximize evaluate
// Các bước:
//   1. Sinh domain D = getCandidates(board)
//   2. Với mỗi (r,c) ∈ D: kiểm tra isConsistent()
//   3. Nếu consistent → tính evaluate(board sau đặt (r,c))
//   4. Prune các ô vi phạm ràng buộc
//   5. Chọn ô consistent có evaluate cao nhất

Move backtrackingCSP(const Board& board) {
    auto t0 = chrono::high_resolution_clock::now();
    int nodesChecked = 0, pruned = 0;

    auto domain = getCandidates(board); // Domain ban đầu

    // Kiểm tra thắng/thua ngay (không cần CSP)
    for (auto [r,c] : domain) {
        Board nb = board; nb[r][c] = AI;
        if (checkWin(nb, AI)) {
            logInfo("BT-CSP", "Thắng ngay → không cần ràng buộc!", GRN);
            return {r, c};
        }
    }
    for (auto [r,c] : domain) {
        Board nb = board; nb[r][c] = HUM;
        if (checkWin(nb, HUM)) {
            logInfo("BT-CSP", "Bắt buộc chặn → C1 vi phạm nếu không chặn!", YLW);
            return {r, c};
        }
    }

    Move best = domain[0];
    int  bSc  = INT_MIN;

    for (auto [r, c] : domain) {
        nodesChecked++;

        // ── Kiểm tra ràng buộc (arc consistency cơ bản) ──────────────
        if (!isConsistent(board, r, c)) {
            pruned++;
            continue; // Prune: vi phạm ràng buộc → bỏ qua
        }

        // ── Gán giá trị và đánh giá ────────────────────────────────
        Board nb = board; nb[r][c] = AI;
        int sc = evaluate(nb);
        if (sc > bSc) { bSc = sc; best = {r, c}; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("BT-CSP",
            "Domain: "+to_string((int)domain.size())+
            " | Kiểm tra: "+YLW+to_string(nodesChecked)+RST+
            " | Pruned: "+RED+to_string(pruned)+RST+
            " ("+to_string(pruned*100/max(1,(int)domain.size()))+"%)"+
            " | Chọn: ("+to_string(best.first)+","+to_string(best.second)+") "+to_string((int)ms)+"ms", RED);
    return best;
}

// ════════════════════════════════════════════════════════
// THUẬT TOÁN 2: FORWARD CHECKING
// ════════════════════════════════════════════════════════
//
// Nguyên lý:
//   • Mở rộng Backtracking: sau mỗi lần GÁN biến X_i = (r,c),
//     ngay lập tức kiểm tra tác động lên domain của biến TƯƠNG LAI
//   • Nếu domain của biến tương lai trở nên rỗng → cắt sớm hơn Backtracking
//
// Forward Checking cho Cờ Caro:
//   Sau khi AI đặt tại (r,c):
//   → Kiểm tra: Đối thủ có nước thắng không? (domain đối thủ sau khi AI đặt)
//   → Nếu CÓ và ta không thể chặn → domain tương lai rỗng → prune
//   → Nếu KHÔNG → nước đi hợp lệ, tiếp tục
//
// Khác biệt với Backtracking:
//   BT:  Kiểm tra ràng buộc CHỈ VỚI biến đã gán
//   FC:  Kiểm tra ràng buộc VỚI biến TƯƠNG LAI → phát hiện mâu thuẫn sớm hơn

// Kiểm tra domain tương lai sau khi AI đặt (r,c)
// Trả về true nếu domain vẫn valid (không rỗng)
bool forwardCheck(const Board& board, int r, int c) {
    Board nb = board; nb[r][c] = AI;

    // Kiểm tra domain đối thủ: đối thủ có thể thắng ngay không?
    auto oppDomain = getCandidates(nb, 1);
    vector<Move> oppWinMoves;

    for (auto [or_, oc] : oppDomain) {
        if (nb[or_][oc] != NONE) continue;
        Board nb2 = nb; nb2[or_][oc] = HUM;
        if (checkWin(nb2, HUM)) {
            oppWinMoves.push_back({or_, oc});
        }
    }

    // Nếu đối thủ có > 1 nước thắng → không thể chặn hết → domain tương lai rỗng
    if (oppWinMoves.size() > 1) {
        return false; // Forward check thất bại: nhiều "fork" không thể chặn
    }
    // Nếu đúng 1 nước thắng → ta phải chặn, nhưng vẫn có thể
    // Nếu 0 nước thắng → an toàn
    return true;
}

Move forwardCheckingCSP(const Board& board) {
    auto t0 = chrono::high_resolution_clock::now();
    int nodesChecked = 0, fcPruned = 0, c1Pruned = 0;

    auto domain = getCandidates(board);

    // Thắng ngay
    for (auto [r,c] : domain) {
        Board nb = board; nb[r][c] = AI;
        if (checkWin(nb, AI)) {
            logInfo("FC-CSP", "Thắng ngay!", GRN);
            return {r, c};
        }
    }
    // Chặn thắng
    for (auto [r,c] : domain) {
        Board nb = board; nb[r][c] = HUM;
        if (checkWin(nb, HUM)) {
            logInfo("FC-CSP", "Bắt buộc chặn!", YLW);
            return {r, c};
        }
    }

    Move best = domain[0];
    int  bSc  = INT_MIN;

    for (auto [r, c] : domain) {
        nodesChecked++;

        // ── Bước 1: Kiểm tra ràng buộc hiện tại (như BT) ─────────────
        if (!isConsistent(board, r, c)) {
            c1Pruned++;
            continue;
        }

        // ── Bước 2: FORWARD CHECKING — kiểm tra domain tương lai ──────
        if (!forwardCheck(board, r, c)) {
            fcPruned++;
            // Nếu tất cả nước đều FC-fail, ta vẫn cần chọn nước ít tệ nhất
            // → Vẫn ghi nhận nhưng với điểm phạt
            Board nb = board; nb[r][c] = AI;
            int sc = evaluate(nb) - 50000; // Phạt vì FC fail
            if (sc > bSc) { bSc = sc; best = {r, c}; }
            continue;
        }

        // ── Bước 3: Nước hợp lệ — đánh giá và ghi nhận ───────────────
        Board nb = board; nb[r][c] = AI;
        int sc = evaluate(nb);
        if (sc > bSc) { bSc = sc; best = {r, c}; }
    }

    auto ms = chrono::duration<double,milli>(chrono::high_resolution_clock::now()-t0).count();
    logInfo("FC-CSP",
            "Domain: "+to_string((int)domain.size())+
            " | C1-pruned: "+RED+to_string(c1Pruned)+RST+
            " | FC-pruned: "+RED+to_string(fcPruned)+RST+
            " | Tổng cắt: "+to_string((c1Pruned+fcPruned)*100/max(1,nodesChecked))+"%"+
            " | Chọn: ("+to_string(best.first)+","+to_string(best.second)+") "+to_string((int)ms)+"ms", RED);
    return best;
}

// ════════════════════════════════════════════════════════
// MAIN
// ════════════════════════════════════════════════════════
int main() {
    cout << BOLD RED
        "\n╔════════════════════════════════════════════════════════╗\n"
        "║  CỜ CARO AI — NHÓM 5: THỎA RÀNG BUỘC (CSP)           ║\n"
        "║  Backtracking CSP  ·  Forward Checking                 ║\n"
        "║  Thắng: 4 liên tiếp  ·  Bàn: 15×15                   ║\n"
        "╚════════════════════════════════════════════════════════╝\n" RST;

    cout << "\nChọn thuật toán:\n"
         << RED "  [1] Backtracking CSP  — kiểm tra ràng buộc khi gán\n" RST
         << YLW "  [2] Forward Checking  — kiểm tra ràng buộc domain tương lai\n" RST
         << "Lựa chọn (1/2): ";
    int c; cin >> c;

    if (c == 1)
        runGame("Backtracking CSP", [](Board& b){ return backtrackingCSP(b); });
    else
        runGame("Forward Checking", [](Board& b){ return forwardCheckingCSP(b); });

    return 0;
}
