# Ghi chép lý thuyết GĐ1 — Heavy-ball Momentum (Polyak)

- **Phụ trách:** TV2 — Trần Tấn Đạt (`24110141`).
- **Đề tài:** B3 — Ngưỡng phân kỳ của bước học (Nhóm 10).
- **Trọng tâm nâng cao:** Miền ổn định lý thuyết và thực nghiệm của Heavy-ball Momentum trên mặt phẳng $(\alpha L, \beta)$.
- **Tài liệu đối chiếu:**
  - Slide `Bai06_Toi_uu_so_1.pdf` (trang 7, 13, 18, 24–27) và `Bai04_Binh_phuong_toi_tieu (1).pdf`.
  - Polyak (1964) (`polyak1964some`), Goh (2017) (`goh2017why`), Nesterov (2018) (`nesterov2018lectures`), Boyd & Vandenberghe (2004) (`boyd2004convex`), Heath (2018) (`heath2018scientific`).
  - *Lưu ý:* Bài 3 trong thư mục tài liệu là nội suy/xấp xỉ hàm, chỉ tham khảo bổ trợ khi cần.

---

## 1. Công thức truy hồi hai bước và biểu diễn ma trận khối $2 \times 2$

### 1.1. Công thức chốt toàn dự án

Xét bài toán tối ưu không ràng buộc hàm khả vi $f : \mathbb{R}^d \to \mathbb{R}$. Công thức Heavy-ball Momentum (Polyak, 1964; Slide Bài 6, tr. 25) được cố định thống nhất cho mã nguồn (`src/optimizers/momentum.py`), kiểm thử và phân tích lý thuyết như sau:

- **Khởi tạo:** $x_{-1} = x_0$, bước học $\alpha > 0$, hệ số quán tính $\beta \in [0, 1)$.
- **Cập nhật với $k = 0, 1, 2, \dots$:**

  $$
  x_{k+1} = x_k - \alpha \nabla f(x_k) + \beta (x_k - x_{k-1}).
  $$

Có thể viết tương đương dưới dạng **vận tốc** $v_k = x_k - x_{k-1}$ ($v_0 = 0$):

$$
v_{k+1} = \beta v_k - \alpha \nabla f(x_k), \qquad x_{k+1} = x_k + v_{k+1}.
$$

- Khi $\beta = 0$: công thức trở thành $x_{k+1} = x_k - \alpha \nabla f(x_k)$, **trùng khít với GD bước cố định** (là một ca kiểm thử bắt buộc trong `tests/test_momentum.py`).
- Khi $\beta$ tiến gần $1$: các thành phần gradient đổi dấu liên tục (vuông góc đáy thung lũng hẹp) triệt tiêu dần, trong khi các thành phần cùng dấu (dọc đáy) được cộng dồn với hệ số nhớ lâu hơn.

### 1.2. Tách mode riêng trên hàm bậc hai SPD

Xét hàm bậc hai lồi mạnh (họ bài toán `P1 Quadratic`, đồng thời đại diện chính xác cho `P2 Ridge` với $A = H$):

$$
f(x) = \frac{1}{2}(x - x^\star)^\top A (x - x^\star), \qquad A = Q \Lambda Q^\top \succ 0,
$$

trong đó $Q$ trực giao ($Q^\top Q = I_d$), $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$ với $0 < \mu = \lambda_1 \le \dots \le \lambda_d = L$, và số điều kiện $\kappa = L / \mu$.

Vì $\nabla f(x_k) = A(x_k - x^\star)$, đặt sai số trong cơ sở vectơ riêng là $e_k = Q^\top (x_k - x^\star)$. Nhân trái công thức truy hồi với $Q^\top$, hệ $d$ chiều tách thành $d$ hệ vô hướng độc lập theo từng trị riêng $\lambda_i$ ($i = 1, \dots, d$):

$$
e_{k+1}^{(i)} = (1 + \beta - \alpha \lambda_i)\, e_k^{(i)} - \beta\, e_{k-1}^{(i)}, \qquad e_{-1}^{(i)} = e_0^{(i)}.
$$

Viết dưới dạng **hệ truy hồi tuyến tính bậc nhất ma trận khối $2 \times 2$**:

```math
\begin{bmatrix} e_{k+1}^{(i)} \\ e_k^{(i)} \end{bmatrix} = \underbrace{\begin{bmatrix} 1 + \beta - \alpha \lambda_i & -\beta \\ 1 & 0 \end{bmatrix}}_{T(\lambda_i)} \begin{bmatrix} e_k^{(i)} \\ e_{k-1}^{(i)} \end{bmatrix} \implies \begin{bmatrix} e_k^{(i)} \\ e_{k-1}^{(i)} \end{bmatrix} = T(\lambda_i)^k \begin{bmatrix} e_0^{(i)} \\ e_0^{(i)} \end{bmatrix}.
```

Tại $\beta = 0$, ma trận chuyển trạng thái trở thành:

```math
T(\lambda_i) = \begin{bmatrix} 1 - \alpha\lambda_i & 0 \\ 1 & 0 \end{bmatrix}
```

có hai trị riêng $1 - \alpha\lambda_i$ và $0$, khớp đúng hệ số co của GD (Slide Bài 6, tr. 19).

---

## 2. Phương trình đặc trưng, bán kính phổ và chứng minh biên ổn định $\alpha L < 2(1+\beta)$

### 2.1. Phương trình đặc trưng và bán kính phổ

Đa thức đặc trưng của $T(\lambda_i)$ là:

$$
p_i(r) = \det\big(r I_2 - T(\lambda_i)\big) = r^2 - (1 + \beta - \alpha \lambda_i)\, r + \beta = 0.
$$

Hai nghiệm của $p_i(r) = 0$ là:

$$
r_{i,\pm} = \frac{(1 + \beta - \alpha \lambda_i) \pm \sqrt{\Delta(\lambda_i)}}{2}, \qquad \Delta(\lambda_i) = (1 + \beta - \alpha \lambda_i)^2 - 4\beta.
$$

Bán kính phổ của từng mode là $\rho\big(T(\lambda_i)\big) = \max\big(|r_{i,+}|, |r_{i,-}|\big)$, và bán kính phổ toàn hệ là:

$$
\rho_{\text{HB}}(\alpha, \beta; \{\lambda_i\}) = \max_{1 \le i \le d} \rho\big(T(\lambda_i)\big).
$$

Hệ hội tụ tiệm cận về $x^\star$ với mọi điểm khởi tạo $x_0 \in \mathbb{R}^d$ khi và chỉ khi $\rho_{\text{HB}} < 1$ (bởi $T(\lambda_i)^k \to 0 \iff \rho(T(\lambda_i)) < 1$).

### 2.2. Chứng minh đầy đủ biên ổn định bằng tiêu chuẩn Jury / Schur–Cohn

Xét đa thức bậc hai hệ số thực monic:

$$
p(r) = r^2 + a_1 r + a_0 = (r - r_1)(r - r_2).
$$

Ta chứng minh cả chiều cần và chiều đủ cho phát biểu:

$$
|r_1| < 1 \;\text{ và }\; |r_2| < 1 \iff |a_0| < 1, \quad p(1) > 0, \quad p(-1) > 0.
$$

- **Chiều cần ($\Rightarrow$):** Giả sử $|r_1|, |r_2| < 1$.
  - Theo định lý Viète, $|a_0| = |r_1 r_2| = |r_1||r_2| < 1$.
  - Nếu $r_1, r_2 \in \mathbb{R}$ thì $1 - r_1 > 0, 1 - r_2 > 0 \implies p(1) = (1-r_1)(1-r_2) > 0$; và $-1 - r_1 < 0, -1 - r_2 < 0 \implies p(-1) = (-1-r_1)(-1-r_2) > 0$.
  - Nếu $r_2 = \overline{r_1}$ thì với mọi $t \in \mathbb{R}$, $p(t) = |t - r_1|^2 > 0$, nên hiển nhiên $p(1) > 0$ và $p(-1) > 0$.
- **Chiều đủ ($\Leftarrow$):** Giả sử $|a_0| < 1$, $p(1) > 0$ và $p(-1) > 0$.
  - *Trường hợp 1 (hai nghiệm thực $r_1, r_2 \in \mathbb{R}$):* Giả sử phản chứng tồn tại $r_1 \ge 1$. Do $p(1) = (1 - r_1)(1 - r_2) > 0$, suy ra cả hai nghiệm đều phải thỏa $r_1 > 1$ và $r_2 > 1$, kéo theo $|a_0| = |r_1 r_2| > 1$, mâu thuẫn với giả thiết $|a_0| < 1$. Tương tự, nếu tồn tại $r_1 \le -1$, điều kiện $p(-1) = (-1 - r_1)(-1 - r_2) > 0$ buộc cả hai nghiệm thỏa $r_1 < -1$ và $r_2 < -1$, cũng dẫn đến $|a_0| = |r_1 r_2| > 1$ (mâu thuẫn). Vậy $-1 < r_1, r_2 < 1$.
  - *Trường hợp 2 (hai nghiệm phức liên hợp $r_2 = \overline{r_1}$):* Vì đa thức có hệ số thực, $a_0 = r_1 r_2 = r_1 \overline{r_1} = |r_1|^2 \ge 0$. Kết hợp $|a_0| < 1$ suy ra:

    $$
    |r_1| = |r_2| = \sqrt{a_0} < 1.
    $$

Áp dụng tiêu chuẩn trên cho $p_i(r)$ với $a_1 = -(1 + \beta - \alpha \lambda_i)$ và $a_0 = \beta$:
1. $|a_0| = |\beta| < 1 \iff \beta \in (-1, 1)$ (thỏa với giả thiết $\beta \in [0, 1)$).
2. $p_i(1) = 1 - (1 + \beta - \alpha \lambda_i) + \beta = \alpha \lambda_i > 0 \iff \alpha > 0$ (do $\lambda_i > 0$).
3. $p_i(-1) = 1 + (1 + \beta - \alpha \lambda_i) + \beta = 2(1 + \beta) - \alpha \lambda_i > 0 \iff \alpha \lambda_i < 2(1 + \beta)$.

Lấy giao điều kiện trên toàn bộ phổ $0 < \mu = \lambda_1 \le \dots \le \lambda_d = L$, ràng buộc khắt khe nhất nằm tại trị riêng lớn nhất $\lambda_{\max} = L$:

$$
\rho_{\text{HB}} < 1 \iff 0 < \alpha < \frac{2(1 + \beta)}{L} \iff 0 < \alpha L < 2(1 + \beta).
$$

- **Hệ quả:** Với cùng hằng số Lipschitz $L$, quán tính $\beta \in [0, 1)$ **mở rộng biên bước học tối đa lên gấp $(1+\beta)$ lần** so với GD ($\alpha L < 2$), tiến tới tiệm cận $4/L$ khi $\beta \to 1^-$.
- **Quan hệ với $\kappa$:** Biên ổn định $\alpha L = 2(1+\beta)$ **chỉ phụ thuộc vào $L = \lambda_{\max}$**, không phụ thuộc trực tiếp vào $\mu$ hay $\kappa$ (miễn là $\mu > 0$ để mode phẳng nhất vẫn có $\alpha \mu > 0$).

### 2.3. Đối chiếu biên GD, Heavy-ball, Nesterov và trực giác tại biên dao động

| Phương án | Phương trình đặc trưng trên mode $\lambda_i$ | Điều kiện ổn định $\rho < 1$ | Hành vi biên khi $\beta \to 1^-$ |
| :--- | :--- | :--- | :--- |
| **GD bước cố định** (`TV1`) | $r - (1 - \alpha\lambda_i) = 0$ | $0 < \alpha L < 2$ | Cố định tại $\alpha L = 2$ |
| **Heavy-ball Momentum** (`TV2`) | $r^2 - (1+\beta-\alpha\lambda_i)r + \beta = 0$ | $0 < \alpha L < 2(1+\beta)$ | **Mở rộng** $\alpha L \to 4^-$ |
| **Nesterov cố định (NAG)** (`TV3`) | $r^2 - (1+\beta)(1-\alpha\lambda_i)r + \beta(1-\alpha\lambda_i) = 0$ | $0 < \alpha L < \dfrac{2(1+\beta)}{1+2\beta}$ | **Thu hẹp** $\alpha L \to \dfrac{4}{3}^+$ |

**Trực giác vật lý tại biên dao động ($e_{k-1} = -e_k$):** Trên hướng riêng lớn nhất $\lambda_{\max} = L$, xét đúng trạng thái dao động đổi dấu biên độ không đổi $e_{k-1} = -e_k$ và $e_{k+1} = -e_k$:
- *GD:* $e_{k+1} = (1 - \alpha L) e_k = -e_k \implies \alpha L = 2$.
- *Heavy-ball:* $e_{k+1} = e_k - \alpha L e_k + \beta(e_k - e_{k-1}) = (1 - \alpha L + 2\beta) e_k = -e_k \implies \alpha L = 2(1 + \beta)$ (quán tính hãm ngược cú giật $-\alpha L e_k$).
- *NAG cố định:* $y_k = e_k + \beta(e_k - e_{k-1}) = (1 + 2\beta) e_k$, suy ra $e_{k+1} = (1 - \alpha L)(1 + 2\beta) e_k = -e_k \implies \alpha L = \dfrac{2(1+\beta)}{1+2\beta}$ (tính gradient tại điểm đẩy trước khuếch đại cú giật đổi dấu).

*(Lưu ý: lập luận tại biên này chỉ mang tính trực giác bổ trợ khi trình bày bảo vệ, không thay thế chứng minh điều kiện cần và đủ bằng tiêu chuẩn Jury ở Mục 2.2.)*

> **Nguyên tắc kiểm chứng độc lập (Mục 1.3 & GĐ3):** Công thức bán kính phổ $\rho_{\text{HB}}, \rho_{\text{NAG}}$ trong `src/experiments/spectral_analysis.py` **chỉ** dùng làm đường biên tham chiếu lý thuyết và đối chứng ở bước kiểm chứng; tuyệt đối **không** gọi trong `src/stopping.py` để gán nhãn trạng thái thực nghiệm của quỹ đạo.

---

## 3. Tốc độ hội tụ, quá độ và giới hạn áp dụng

### 3.1. Tám chế độ động lực học theo biệt thức $\Delta(\lambda_i)$

Với $0 < \beta < 1$, đặt $s = \alpha \lambda_i$ và ba mốc:

$$
a = (1 - \sqrt{\beta})^2, \qquad c = (1 + \sqrt{\beta})^2, \qquad b = 2(1 + \beta).
$$

Dễ kiểm chứng $0 < a < c < b$ (vì $b - c = (1 - \sqrt{\beta})^2 = a > 0$) và biệt thức phân tích thành:

$$
\Delta(\lambda_i) = (1 + \beta - s)^2 - 4\beta = (s - a)(s - c).
$$

| Khoảng giá trị $s = \alpha \lambda_i$ | Dấu $\Delta(\lambda_i)$ | Loại nghiệm và hành vi động lực học của mode $\lambda_i$ |
| :--- | :--- | :--- |
| $s = 0$ | $> 0$ | Có nghiệm $r = 1$; không ổn định tiệm cận. |
| $0 < s < a$ | $> 0$ | Hai nghiệm thực dương phân biệt trong $(0, 1)$; hội tụ tiệm cận (quá tắt dần). |
| $s = a$ | $= 0$ | Nghiệm thực kép dương $r = \sqrt{\beta}$ (tắt dần tới hạn). |
| $a < s < c$ | $< 0$ | Hai nghiệm phức liên hợp; **bán kính phổ $\rho(T(\lambda_i)) = \sqrt{\beta}$** (lưu ý là **$\sqrt{\beta}$**, không phải $\beta$). |
| $s = c$ | $= 0$ | Nghiệm thực kép âm $r = -\sqrt{\beta}$ (tắt dần tới hạn có đổi dấu). |
| $c < s < b$ | $> 0$ | Hai nghiệm thực âm phân biệt trong $(-1, 0)$; ổn định tiệm cận nhưng có thể dao động đổi dấu chậm. |
| $s = b$ | $> 0$ | Có nghiệm $r = -1$; không hội tụ tiệm cận theo mode ở biên nếu mode này được kích hoạt. |
| $s > b$ | $> 0$ | Có nghiệm thực $< -1$; mất ổn định (phân kỳ). |

*Ví dụ minh họa tại $\beta = 0.50$:* biên dưới vùng phức $a = 1.5 - \sqrt{2} \approx 0.0858$, biên trên vùng phức $c = 1.5 + \sqrt{2} \approx 2.9142$, biên ổn định $b = 3.0000$, bán kính phổ vùng phức $\sqrt{\beta} \approx 0.7071$.

> *Lưu ý:* Trong vùng nghiệm phức ($a < s < c$), các mode có cùng bán kính phổ $\sqrt{\beta}$ chỉ đồng nghĩa có cùng **hệ số co tiệm cận**, không có nghĩa sai số ở từng bước sẽ giảm giống hệt nhau (pha dao động và trạng thái khởi tạo có thể khác nhau).

### 3.2. Tham số tối ưu của Polyak và điều kiện áp dụng cho $O(\sqrt{\kappa})$

Trên **hàm bậc hai SPD** có phổ nằm trong $[\mu, L]$ với $\mu, L$ đã biết, đặt đồng thời $\alpha\mu = a$ và $\alpha L = c$ thu được bộ tham số tối ưu tiệm cận của Polyak (1964):

$$
\alpha^\star = \frac{4}{(\sqrt{L} + \sqrt{\mu})^2}, \qquad \beta^\star = \left(\frac{\sqrt{L} - \sqrt{\mu}}{\sqrt{L} + \sqrt{\mu}}\right)^2 = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2, \qquad \rho^\star_{\text{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}.
$$

Đối chiếu với GD tối ưu ($\alpha^\star_{\text{GD}} = \frac{2}{L+\mu}$, $\rho^\star_{\text{GD}} = \frac{\kappa - 1}{\kappa + 1}$):

| $\kappa$ | $\rho^\star_{\text{GD}}$ | $\rho^\star_{\text{HB}}$ |
| ---: | ---: | ---: |
| 10 | 0.8182 | 0.5195 |
| 100 | 0.9802 | 0.8182 |
| 1000 | 0.9980 | 0.9387 |
| 10000 | 0.9998 | 0.9802 |

Ở mức tiệm cận theo dung sai $\varepsilon$, quy luật số vòng lặp là:

$$
\text{GD}: \; O\!\left(\kappa \log\frac{1}{\varepsilon}\right) \qquad \text{so với} \qquad \text{Heavy-ball}: \; O\!\left(\sqrt{\kappa} \log\frac{1}{\varepsilon}\right).
$$

**Điều kiện áp dụng quan trọng:** Quy luật $O(\sqrt{\kappa})$ **không đúng mặc nhiên với mọi cách chọn $(\alpha, \beta)$** (ví dụ không thể mặc nhiên kỳ vọng $O(\sqrt{\kappa})$ nếu giữ cố định $\beta = 0.9$ cho mọi mức $\kappa$), và vẫn chịu ảnh hưởng của quá độ do nghiệm kép (khối Jordan) tại đúng điểm tối ưu $(\alpha^\star, \beta^\star)$, cũng như không tự động suy rộng toàn cục sang hàm lồi mạnh phi tuyến.

### 3.3. Tính không chuẩn (non-normality), hiệu ứng quá độ và nghịch lý miền rộng

1. **Quá độ do tính không chuẩn ($T^\top T \neq T T^\top$):** Tính chất gây ra hiện tượng sai số tăng tạm thời dù hệ ổn định chính xác là **tính không chuẩn (non-normality)**, không đơn thuần là tính không đối xứng. Với $T = T(\lambda_i)$ và $\beta \in [0, 1)$, kiểm tra trực tiếp phần tử $(2, 2)$ cho thấy:

   $$
   (T^\top T)_{22} = \beta^2 < 1 = (T T^\top)_{22} \implies T^\top T \neq T T^\top.
   $$

   Với ma trận không chuẩn, $\rho(T) < 1$ đảm bảo $T^k \to 0$ (theo công thức Gelfand $\lim_{k\to\infty}\lVert T^k \rVert_2^{1/k} = \rho(T)$) nhưng **không đảm bảo** $\lVert T^{k+1} z \rVert_2 \le \lVert T^k z \rVert_2$ với mọi $k$. Ngoài ra, tại các mốc nghiệm kép $s = a$ hoặc $s = c$, ma trận $T(\lambda_i)$ có khối Jordan $2 \times 2$ sinh thừa số $k \rho^{k-1}$ trước khi suy giảm mũ.
   - *Hệ quả cho thiết kế thực nghiệm:* Không thể dùng một bước tăng sai số đơn lẻ để kết luận thuật toán phân kỳ; `src/stopping.py` phải kết hợp ngưỡng tăng lớn (`divergence_factor`) và độ dốc hồi quy ở cửa sổ sau (`regression_window`).
2. **Miền ổn định rộng $\neq$ hội tụ nhanh:** Khi chọn $(\alpha L, \beta)$ nằm trong dải sát biên trên $c < \alpha L < b$ (tức $\Delta(L) > 0$), một nghiệm thực âm tiến sát $-1$ khiến $\rho_{\text{HB}} \to 1^-$. Tương tự, trên bài toán điều kiện tốt ($\kappa$ nhỏ), chọn $\beta$ quá lớn (như $\beta = 0.95\text{–}0.99$) làm sàn nghiệm phức $\sqrt{\beta} \approx 0.975\text{–}0.995$, hội tụ chậm hơn hẳn GD tại $\alpha = 1/L$.

### 3.4. Giới hạn lý thuyết trên bài toán phi tuyến (`P3 Logistic`)

Trên hồi quy Logistic có chính quy hóa $L_2$ (Slide Bài 6, tr. 13, 18), Hessian thay đổi theo $w$:

$$
H(w) = \frac{1}{m} X^\top D(w) X + \lambda I_d, \qquad D_{ii}(w) = \sigma(z_i)\big(1 - \sigma(z_i)\big) \le \frac{1}{4},
$$

với cận Lipschitz toàn cục:

$$
L_{\text{global}} = \frac{\lambda_{\max}(X^\top X)}{4m} + \lambda.
$$

Tại $w = 0$, mọi $z_i = 0$ nên $D_{ii}(0) = 1/4$: **chặn $L_{\text{global}}$ thực sự đạt được** trên toàn miền (không nên gọi là chặn bảo thủ trên toàn miền). Tuy vậy, nó có thể lớn hơn đáng kể so với độ cong cục bộ tại nghiệm $w^\star$. Cần phân biệt rạch ròi ba đại lượng:

| Đại lượng | Ý nghĩa |
| :--- | :--- |
| $L_{\text{global}} = \lambda_{\max}(X^\top X)/(4m) + \lambda$ | Độ cong lớn nhất trên toàn miền (đạt được tại $w = 0$). |
| $L_{\text{local}} = \lambda_{\max}(H(w^\star))$ | Độ cong lớn nhất cục bộ tại nghiệm $w^\star$. |
| **Ngưỡng thực nghiệm** | Phụ thuộc điểm đầu $x_0$, cặp $(\alpha, \beta)$, quỹ đạo đi qua và ngân sách quan sát hữu hạn. |

Điều kiện $0 < \alpha < \frac{2(1+\beta)}{L_{\text{global}}}$ **không phải điều kiện cần và đủ** cho hội tụ toàn cục của Heavy-ball trên Logistic. Vì vậy mọi dự đoán về biên quan sát trên `P3 Logistic` (chẳng hạn `H2.3`) đều là **giả thuyết thực nghiệm**, không phải định lý suy rộng từ hàm bậc hai.

---

## 4. Ví dụ kiểm chứng tính tay (Slide Bài 6, tr. 26 & `tests/test_momentum.py`)

Xét hàm bậc hai $f(x) = 0.5\, x_1^2 + 2.5\, x_2^2$, suy ra $\nabla f(x) = (x_1,\, 5x_2)^\top$, $H = \operatorname{diag}(1, 5)$ ($\mu = 1, L = 5, \kappa = 5$). Chọn $x_{-1} = x_0 = (5, 1)^\top$, $\alpha = 0.2$, $\beta = 0.5$:

- **Bước 1** ($\nabla f(x_0) = (5, 5)^\top$, $x_0 - x_{-1} = (0, 0)^\top$):

  $$
  x_1 = (5, 1) - 0.2\,(5, 5) + 0.5\,(0, 0) = (4.0,\, 0.0).
  $$

- **Bước 2** ($\nabla f(x_1) = (4, 0)^\top$, $x_1 - x_0 = (-1, -1)^\top$):

  $$
  x_2 = (4, 0) - 0.2\,(4, 0) + 0.5\,(-1, -1) = (3.2, 0) + (-0.5, -0.5) = (2.7,\, -0.5).
  $$

- **Bước 3** ($\nabla f(x_2) = (2.7, -2.5)^\top$, $x_2 - x_1 = (-1.3, -0.5)^\top$):

  $$
  x_3 = (2.7, -0.5) - 0.2\,(2.7, -2.5) + 0.5\,(-1.3, -0.5) = (2.16, 0.0) + (-0.65, -0.25) = (1.51,\, -0.25).
  $$

Đối chiếu lý thuyết tại $(\alpha = 0.2, \beta = 0.5, L = 5)$:
- Ngưỡng ổn định: GD $= 2/5 = 0.4$; **Heavy-ball $= 2(1.5)/5 = 0.6$**; NAG cố định $= 2(1.5)/(2\cdot 5) = 0.3$.
- Biệt thức: $\Delta(\lambda_1) = (1.5 - 0.2)^2 - 2 = -0.31 < 0$ và $\Delta(\lambda_2) = (1.5 - 1.0)^2 - 2 = -1.75 < 0$ $\Rightarrow$ cả hai mode nằm trong vùng nghiệm phức, cùng bán kính phổ $\rho_{\text{HB}} = \sqrt{0.5} \approx 0.7071$.
- Bộ ba $(x_1, x_2, x_3)$ trên được dùng làm ca kiểm thử khớp tuyệt đối trong `tests/test_momentum.py`.

---

## 5. Cơ sở toán học cho bài toán `P2 Ridge` và độ phức tạp lý thuyết (`T4`)

### 5.1. Công thức chuẩn hóa $1/m$ và các đặc tính đo được

Theo Slide Bài 6 (tr. 7, 13, 18), bài toán `P2 Ridge` với ma trận thiết kế $X \in \mathbb{R}^{m \times d}$, nhãn $y \in \mathbb{R}^m$ và $\lambda > 0$ có dạng:

$$
f(w) = \frac{1}{2m}\lVert Xw - y \rVert_2^2 + \frac{\lambda}{2}\lVert w \rVert_2^2,
$$

$$
\nabla f(w) = \frac{1}{m} X^\top (Xw - y) + \lambda w, \qquad H = \frac{1}{m} X^\top X + \lambda I_d \succ 0.
$$

Vì $v^\top H v = \frac{1}{m}\lVert Xv \rVert_2^2 + \lambda\lVert v \rVert_2^2 \ge \lambda\lVert v \rVert_2^2 > 0$, hàm lồi mạnh toàn cục với:

$$
L = \frac{\lambda_{\max}(X^\top X)}{m} + \lambda, \qquad \mu = \frac{\lambda_{\min}(X^\top X)}{m} + \lambda, \qquad \kappa = \frac{L}{\mu}.
$$

### 5.2. Nghiệm đối chứng qua phân rã QR/SVD trên hệ mở rộng

Đặt hệ bình phương tối tiểu mở rộng:

```math
B = \begin{bmatrix} X / \sqrt{m} \\ \sqrt{\lambda}\, I_d \end{bmatrix}, \qquad b = \begin{bmatrix} y / \sqrt{m} \\ 0_d \end{bmatrix} \implies w^\star = \arg\min_{w \in \mathbb{R}^d} \lVert Bw - b \rVert_2^2.
```

Hessian của bài toán Ridge chính là $H = B^\top B = \frac{1}{m}X^\top X + \lambda I_d$, nên quan hệ số điều kiện chính xác là:

$$
\kappa_2(H) = \kappa_2(B)^2
$$

*(không nhất thiết bằng $\kappa_2(X)^2$ do đã có số hạng chính quy hóa $\lambda I_d$)*. Giải trực tiếp hệ $Bw \approx b$ bằng phân rã QR/SVD (`scipy.linalg.lstsq`, Slide Bài 4) tránh việc lập tường minh phương trình chuẩn $B^\top B$, qua đó giảm nguy cơ mất độ chính xác số. Tuy nhiên, mức sai lệch thực tế của `np.linalg.solve` còn phụ thuộc vào $\kappa_2(H)$, hệ số $\lambda$ và phương pháp giải cụ thể. Không dùng trọng số sinh dữ liệu làm nghiệm đối chứng vì khi có nhiễu quan sát và số hạng phạt $\lambda > 0$, nghiệm cực tiểu đúng $w^\star$ của Ridge lệch khỏi trọng số sinh dữ liệu thật. Thay vì chỉ đòi hỏi $\lVert \nabla f(w^\star) \rVert_2 \approx \varepsilon_{\text{máy}}$ (khá chặt và phụ thuộc thang đo dữ liệu cùng số điều kiện của bài toán), với nghiệm tham chiếu tính được $w_{\text{ref}}$, ta phân biệt $w_{\text{ref}}$ với nghiệm đúng $w^\star$ và kiểm chứng định lượng bằng cận sai số lồi mạnh (từ $\nabla f(w_{\text{ref}}) = H(w_{\text{ref}} - w^\star)$ và $H \succeq \mu I_d$, $\mu \ge \lambda$):

$$
\lVert w_{\text{ref}} - w^\star \rVert_2 \le \frac{\lVert \nabla f(w_{\text{ref}}) \rVert_2}{\mu} \le \frac{\lVert \nabla f(w_{\text{ref}}) \rVert_2}{\lambda}.
$$

Cận này sẽ được sử dụng trực tiếp khi xây dựng kiểm thử trong `tests/test_ridge.py`.

### 5.3. Bậc độ phức tạp lý thuyết và quy ước trục `log-log` (cơ sở cho `src/experiments/complexity.py`)

Trên `P2 Ridge` với $X \in \mathbb{R}^{m \times d}$ và cố định số vòng lặp $K$ (Slide Bài 6, tr. 27):

- **Thời gian:** Mỗi vòng lặp tính `Xw` và `X.T @ r` tốn $O(md)$; bước cập nhật quán tính của Heavy-ball chỉ thêm $O(d)$ phép toán vectơ. Tổng thời gian là $T(m, d) = O(K \cdot md)$.
  - Nếu đặt biến kích thước $N = md$ và vẽ `log(T)` theo **`log(md)`**: độ dốc lý thuyết là **$1.0$**.
  - Nếu vẽ `log(T)` theo **`log(d)`** khi giữ tỷ lệ $m = 16d$ (như bộ kích cỡ `(256,16)` $\to$ `(4096,256)` trong `config.yaml`): $md = 16d^2$ nên độ dốc lý thuyết là **$2.0$**.
- **Bốn thành phần bộ nhớ cần tách biệt khi đo:**
  1. *Bộ nhớ dữ liệu:* $O(md)$ để lưu ma trận $X$.
  2. *Bộ nhớ trạng thái thuật toán:* $O(d)$ — Heavy-ball chỉ thêm đúng **1 vectơ $x_{k-1}$** so với GD.
  3. *Bộ nhớ tạm phục vụ tính gradient:* $O(m)$ cho các mảng trung gian như vectơ phần dư $r = Xw - y \in \mathbb{R}^m$ (đáng chú ý khi $m = 16d$, phần này lớn hơn bộ nhớ trạng thái $O(d)$ của Heavy-ball và được tính vào bộ nhớ đỉnh đo được).
  4. *Bộ nhớ lưu lịch sử quỹ đạo:* $O(K)$ nếu lưu các đại lượng vô hướng (sai số, chuẩn gradient, giá trị hàm) hoặc $O(Kd)$ nếu lưu toàn bộ điểm lặp $x_k$.
- **Sai lệch kỳ vọng giữa độ dốc thực nghiệm và lý thuyết:** Ở kích cỡ nhỏ như $(256, 16)$ ($md = 4096$), chi phí cố định của thông dịch Python, kiểm tra dừng và ghi log chiếm tỷ trọng đáng kể so với phép nhân ma trận BLAS, có thể làm độ dốc `log-log` đo được nhỏ hơn bậc lý thuyết và chỉ tiến gần giá trị lý thuyết khi $(m, d)$ đủ lớn.
