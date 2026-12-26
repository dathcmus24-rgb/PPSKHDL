"""Họ bài toán P3 — Hồi quy Logistic nhị phân có chính quy hóa L2.

Phụ trách chính: TV3 (Giai đoạn 2 — Bàn giao cho cả nhóm).

Công thức chuẩn hóa 1/m với nhãn y_i in {0, 1} (theo Slide Bài 6, trang 7 & 18):
    f(w) = (1 / m) * sum_{i=1}^m [log(1 + exp(z_i)) - y_i * z_i] + (lambda / 2) * ||w||_2^2,  z = X w
    grad f(w) = (1 / m) * X^T (sigma(X w) - y) + lambda * w
    Hessian(w) = (1 / m) * X^T D(w) X + lambda * I,  D_ii = sigma(z_i) * (1 - sigma(z_i))
    L_global = lambda_max(X^T X) / (4 * m) + lambda
"""
import numpy as np
from scipy.optimize import minimize


def sigmoid(z):
    """Tính xác suất nhãn 1 ổn định với cả logit âm và dương lớn."""
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))


class LogisticProblem:
    name = "logistic"

    def __init__(self, X, y, reg_lambda, *, ref_solver="L-BFGS-B",
                 ref_gtol=1e-13, ref_maxiter=5000):
        # Mỗi dòng của X tương ứng với một nhãn trong y.
        self.X = np.array(X, dtype=float, copy=True)
        self.y = np.array(y, dtype=float, copy=True)
        if self.X.ndim != 2 or not self.X.size or not np.isfinite(self.X).all():
            raise ValueError("X phải là ma trận hữu hạn, không rỗng.")
        self.n_samples, self.dim = self.X.shape
        if self.y.shape == (self.n_samples, 1):
            self.y = self.y[:, 0]
        if self.y.shape != (self.n_samples,) or not np.isin(self.y, [0, 1]).all():
            raise ValueError("Mỗi mẫu phải có một nhãn 0 hoặc 1.")
        self.reg_lambda = float(reg_lambda)
        if not np.isfinite(self.reg_lambda) or self.reg_lambda <= 0:
            raise ValueError("reg_lambda phải hữu hạn và dương.")
        if ref_solver not in ("L-BFGS-B", "Newton"):
            raise ValueError("ref_solver phải là L-BFGS-B hoặc Newton.")
        if not np.isfinite(ref_gtol) or ref_gtol <= 0:
            raise ValueError("ref_gtol phải hữu hạn và dương.")
        if not isinstance(ref_maxiter, int) or ref_maxiter < 1:
            raise ValueError("ref_maxiter phải là số nguyên dương.")
        self.ref_solver = ref_solver
        self.ref_gtol = ref_gtol
        self.ref_maxiter = ref_maxiter
        self.X.setflags(write=False)
        self.y.setflags(write=False)
        self._signs = 2 * self.y - 1
        self._w_ref = None

    def _check_weights(self, w):
        w = np.asarray(w, dtype=float)
        if w.shape != (self.dim,):
            raise ValueError("w phải là vectơ có một trọng số cho mỗi cột của X.")
        return w

    def loss(self, w):
        """Tính mất mát trung bình trên các mẫu và cộng phần phạt L2."""
        w = self._check_weights(w)
        z = self.X @ w
        data_loss = np.logaddexp(0.0, -self._signs * z).mean()
        penalty = 0.5 * self.reg_lambda * (w @ w)
        return float(data_loss + penalty)

    def grad(self, w):
        """Tính gradient tại w để thuật toán cập nhật trọng số."""
        w = self._check_weights(w)
        z = self.X @ w
        # Dạng tương đương sigmoid(z) - y giữ được sai số nhỏ khi y = 1.
        residual = -self._signs * sigmoid(-self._signs * z)
        data_grad = self.X.T @ residual / self.n_samples
        return data_grad + self.reg_lambda * w

    def hessian(self, w):
        """Đo độ cong tại w bằng Hessian của hàm mục tiêu."""
        w = self._check_weights(w)
        z = self.X @ w
        t = np.exp(-np.abs(z))
        curvature = t / (1.0 + t) ** 2
        weighted_X = curvature[:, None] * self.X
        return (self.X.T @ weighted_X) / self.n_samples + self.reg_lambda * np.eye(self.dim)

    def lipschitz_constant(self):
        """Trả về cận Lipschitz toàn cục L của gradient để chọn bước học."""
        gram = self.X.T @ self.X
        largest_eigenvalue = np.linalg.eigvalsh(gram)[-1]
        return float(largest_eigenvalue / (4.0 * self.n_samples) + self.reg_lambda)

    def reference_solution(self):
        """Trả về bản sao nghiệm tham chiếu đạt dung sai chuẩn gradient L2."""
        if self._w_ref is not None:
            return self._w_ref.copy()

        w = np.zeros(self.dim)
        remaining = self.ref_maxiter
        if self.ref_solver == "L-BFGS-B":
            result = minimize(self.loss, w, jac=self.grad, method="L-BFGS-B",
                              options={"gtol": self.ref_gtol, "maxiter": remaining})
            w = result.x
            remaining -= result.nit

        # L-BFGS-B có thể dừng vì loss thay đổi rất ít trước khi đạt ref_gtol.
        for iteration in range(remaining + 1):
            gradient = self.grad(w)
            if np.linalg.norm(gradient) <= self.ref_gtol:
                self._w_ref = w
                return w.copy()
            if iteration == remaining:
                break
            direction = np.linalg.solve(self.hessian(w), gradient)
            step = 1.0
            # Gần nghiệm, so sánh chuẩn gradient để tránh làm tròn loss.
            while step > 1e-15:
                candidate = w - step * direction
                if np.linalg.norm(self.grad(candidate)) < np.linalg.norm(gradient):
                    w = candidate
                    break
                step *= 0.5
            else:
                break
        raise RuntimeError("Không đạt dung sai gradient của nghiệm tham chiếu Logistic.")

    def reference_error_bound(self):
        """Ước lượng cận sai số nghiệm từ tính lồi mạnh với hệ số lambda."""
        return float(np.linalg.norm(self.grad(self.reference_solution())) / self.reg_lambda)

    def local_eigenvalues(self):
        """Trị riêng Hessian tại nghiệm tham chiếu, theo thứ tự tăng dần."""
        return np.linalg.eigvalsh(self.hessian(self.reference_solution()))

    def condition_number(self):
        """Số điều kiện cục bộ tại nghiệm, khác với cận toàn cục L/lambda."""
        eigenvalues = self.local_eigenvalues()
        return float(eigenvalues[-1] / eigenvalues[0])


def generate_logistic_problem(n_samples, dim, reg_lambda, *, seed, feature_scale=1.0,
                              correlation=0.0, **reference_options):
    """Sinh đặc trưng tương quan và nhãn Bernoulli từ cùng một seed."""
    if n_samples < 1 or dim < 1:
        raise ValueError("Số mẫu và số đặc trưng phải dương.")
    if not np.isfinite(feature_scale) or feature_scale < 1:
        raise ValueError("feature_scale phải hữu hạn và >= 1.")
    if not 0 <= correlation < 1:
        raise ValueError("correlation phải thuộc [0, 1).")

    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, dim))
    if correlation:
        indices = np.arange(dim)
        covariance = correlation ** np.abs(indices[:, None] - indices[None, :])
        X = X @ np.linalg.cholesky(covariance).T
    # Sinh nhãn từ dữ liệu gốc để giữ nguyên y khi đổi thang đo.
    weights = rng.standard_normal(dim)
    logits = X @ weights
    weight_norm = np.linalg.norm(weights)
    probabilities = sigmoid(logits / weight_norm if weight_norm else logits)
    y = rng.binomial(1, probabilities)

    # Chỉ thay đổi thang đo của từng cột sau khi đã sinh nhãn.
    scales = np.geomspace(1.0, feature_scale, dim)
    X *= scales
    problem = LogisticProblem(X, y, reg_lambda, **reference_options)
    problem.name = f"logistic_m{n_samples}_d{dim}_s{feature_scale:g}_r{correlation:g}_l{reg_lambda:g}"
    return problem


def logistic_from_config(config, *, feature_scale=None, correlation=None, seed=None):
    """Đọc cấu hình P3 và cho phép chọn riêng từng điểm trong lưới thí nghiệm."""
    cfg = config["problems"]["logistic"]
    return generate_logistic_problem(
        cfg["n_samples"], cfg["dim"], cfg["reg_lambda"],
        seed=config["seeds"]["data_generation"] if seed is None else seed,
        feature_scale=cfg["feature_scales"][0] if feature_scale is None else feature_scale,
        correlation=cfg["correlations"][0] if correlation is None else correlation,
        ref_solver=cfg["ref_solver"], ref_gtol=cfg["ref_gtol"], ref_maxiter=cfg["ref_maxiter"],
    )
