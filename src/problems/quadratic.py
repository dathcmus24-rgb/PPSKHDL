"""Problems_1: Ham bac hai voi ma tran doi xung xac dinh duong (SPD).

Muc dich:
    Xay dung bai toan kiem thu co nghiem biet truoc x_star de doi chung Gradient Descent buoc co dinh va Gradient Descent voi Armijo.

Dang ham muc tieu:
    f(x) = 0.5 * (x - x_star)^T @ A @ (x - x_star)
    grad_f(x) = A @ (x - x_star) = A @ x - b
    H(x) = A = Q @ Lambda @ Q^T

Trong do:
    x_star la nghiem toi uu duoc dat truoc.
    b = A @ x_star.
    Q la ma tran truc giao, Q^T @ Q = I.
    Lambda la ma tran duong cheo chua cac tri rieng duong.
    A la ma tran doi xung xac dinh duong (SPD).

"""
from pathlib import Path

import numpy as np
import yaml

from src.interfaces import Matrix, Vector


class LoiBaiToanBacHaiError(ValueError):
    """Bao loi khi tham so cua bai toan bac hai khong hop le."""

def _doc_config_mac_dinh() -> dict:
    """Doc config.yaml tai thu muc goc cua du an neu ton tai."""
    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    if not config_path.is_file():
        return {}
    with config_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data if isinstance(data, dict) else {}

def _kiem_tra_so_chieu(dim: int) -> None:
    """Kiem tra so chieu la so nguyen duong."""
    if type(dim) is not int or dim < 1:
        raise LoiBaiToanBacHaiError("So chieu dim phai la so nguyen duong.")

def sinh_ma_tran_truc_giao(dim: int, rng: np.random.Generator) -> Matrix:
    """Sinh Q truc giao bang phan ra QR va chuan hoa dau cac cot cua Q."""
    _kiem_tra_so_chieu(dim)
    # M_ij ~ N(0, 1)
    m = rng.normal(size=(dim, dim))

    # M = Q@R, Q^T Q = I, R la ma tran tam giac tren
    q, r = np.linalg.qr(m)

    # s_j = 1 neu R_jj >= 0, nguoc lai s_j = -1
    signs = np.where(np.diag(r) >= 0, 1.0, -1.0)

    # Q_moi = Q@diag(s_1, ..., s_d)
    return q * signs

class QuadraticProblem:
    """Tao ham bac hai loi manh co nghiem duy nhat va pho Hessian biet truoc."""

    def __init__(
        self,
        dim: int | None = None,
        L: float | None = None,
        kappa: float | None = None,
        rotation: str | None = None,
        seed: int | None = None,
        eigenvalues_override: Vector | list[float] | None = None,
        x_star_override: Vector | list[float] | None = None,
        dtype: str | None = None,
    ) -> None:
        """Khoi tao bai toan P1 tu tham so truyen vao hoac mac dinh trong config.yaml."""
        config = _doc_config_mac_dinh()
        cfg = config.get("problems", {}).get("quadratic", {})
        seeds_cfg = config.get("seeds", {})
        runtime_cfg = config.get("runtime", {})

        if dim is None:
            dim = cfg.get("dim", 20)
        if L is None:
            L = float(cfg.get("default_L", cfg.get("L", 10.0)))
        if kappa is None:
            kappa = float(cfg.get("default_kappa", cfg.get("kappa", 10.0)))
        if rotation is None:
            rotation = str(cfg.get("default_rotation", cfg.get("rotation", "orthogonal")))
        if seed is None:
            seed = int(seeds_cfg.get("data_generation", 2026))
        if dtype is None:
            dtype = str(runtime_cfg.get("dtype", "float64"))
        if eigenvalues_override is None:
            eigenvalues_override = cfg.get("eigenvalues_override")
        if x_star_override is None:
            x_star_override = cfg.get("x_star_override")

        self.dominant_mode_weight = float(cfg.get("dominant_mode_init_weight", 0.2))

        if rotation not in ("diagonal", "orthogonal"):
            raise LoiBaiToanBacHaiError(f"rotation khong hop le: {rotation}")

        if dtype not in ("float32", "float64"):
            raise LoiBaiToanBacHaiError("dtype phai la float32 hoac float64.")
        self.np_dtype = np.dtype(dtype).type

        if eigenvalues_override is not None:
            eig_arr = np.asarray(eigenvalues_override, dtype=np.float64)
            if (
                eig_arr.ndim != 1
                or eig_arr.size == 0
                or not np.isfinite(eig_arr).all()
                or np.any(eig_arr <= 0)
            ):
                raise LoiBaiToanBacHaiError("eigenvalues_override phai la vector 1D duong.")
            eig_arr = np.sort(eig_arr)
            self.dim = int(eig_arr.size)
            self.eigenvalues = eig_arr
            # mu = lambda_1
            self.mu_val = float(eig_arr[0])
            # L = lambda_d
            self.L_val = float(eig_arr[-1])
            # kappa = lambda_max / lambda_min = L / mu
            self.kappa_val = self.L_val / self.mu_val
        else:
            _kiem_tra_so_chieu(dim)
            if not np.isfinite([L, kappa]).all() or float(L) <= 0.0 or float(kappa) < 1.0:
                raise LoiBaiToanBacHaiError("Can dim >= 1, L > 0 va kappa >= 1.")
            self.dim = int(dim)
            self.L_val = float(L)
            self.kappa_val = float(kappa)
            # mu = L / kappa
            self.mu_val = self.L_val / self.kappa_val
            if self.dim == 1:
                # d = 1 => mu = L
                self.mu_val = self.L_val
                # kappa = L / L = 1
                self.kappa_val = 1.0
                # lambda_1 = L
                self.eigenvalues = np.array([self.L_val], dtype=np.float64)
            else:
                # lambda_i = mu * (L / mu)^{(i - 1) / (d - 1)} voi i = 1..d
                eigs = np.geomspace(self.mu_val, self.L_val, num=self.dim, dtype=np.float64)
                self.eigenvalues = eigs

        self.rotation = rotation
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)

        if rotation == "diagonal" or self.dim == 1:
            # Q = I_d
            self.Q = np.eye(self.dim, dtype=np.float64)
            # A = Lambda = diag(lambda_1, ..., lambda_d)
            mat_a = np.diag(self.eigenvalues)
        else:
            # Q^T Q = I_d
            self.Q = sinh_ma_tran_truc_giao(self.dim, rng)
            # A = Q * Lambda * Q^T
            mat_a = (self.Q * self.eigenvalues) @ self.Q.T
            # A <- 0.5 * (A + A^T) de giu tinh doi xung sau khi lam tron
            mat_a = 0.5 * (mat_a + mat_a.T)

        if x_star_override is not None:
            x_star_64 = np.asarray(x_star_override, dtype=np.float64).copy()
            if x_star_64.shape != (self.dim,) or not np.isfinite(x_star_64).all():
                raise LoiBaiToanBacHaiError("x_star_override phai huu han va dung so chieu.")
        else:
            # x_star ~ N(0, I_d) / sqrt(d)
            x_star_64 = rng.normal(0.0, 1.0, size=self.dim) / np.sqrt(float(self.dim))

        # b = A * x_star
        b_64 = mat_a @ x_star_64
        # A x_solve = b, giai truc tiep de kiem tra lai x_star
        x_solve_64 = np.linalg.solve(mat_a, b_64)
        # sai_lech_doi_chung = ||x_solve - x_star||_2
        self._solver_discrepancy = float(np.linalg.norm(x_solve_64 - x_star_64))

        self.A = mat_a.astype(self.np_dtype)
        self.b = b_64.astype(self.np_dtype)
        self.x_star = x_star_64.astype(self.np_dtype)
        self._x_star_64 = x_star_64
        self._A_64 = mat_a
        self.name: str = (
            f"P1_Quadratic_d{self.dim}_L{self.L_val:g}_kappa{self.kappa_val:g}_{self.rotation}"
        )

    def sample_initial_point(
        self,
        init_seed: int,
        dominant_mode_weight: float | None = None,
    ) -> Vector:
        """Sinh diem khoi tao x0 cho bai toan."""
        if dominant_mode_weight is None:
            dominant_mode_weight = self.dominant_mode_weight
        if not np.isfinite(dominant_mode_weight) or dominant_mode_weight == 0:
            raise LoiBaiToanBacHaiError("Trong so phai huu han va khac 0.")
        rng = np.random.default_rng(int(init_seed))
        # z ~ N(0, I_d)
        noise_dir = rng.normal(0.0, 1.0, size=self.dim)
        # q_max = cot cuoi cua Q ung voi lambda_max = L
        q_max = self.Q[:, -1]
        # z_perp = z - (q_max^T z) q_max
        noise_dir -= np.dot(noise_dir, q_max) * q_max
        # x0 = x_star + z_perp + w q_max
        x0 = self._x_star_64 + noise_dir + float(dominant_mode_weight) * q_max
        return x0.astype(self.np_dtype)

    def _vector(self, x: Vector) -> Vector:
        """Kiem tra kich thuoc va giu do chinh xac cua vector dau vao."""
        arr = np.asarray(x)
        if arr.shape != (self.dim,):
            raise LoiBaiToanBacHaiError("Vector x phai co dung dim phan tu.")
        dtype = np.float32 if arr.dtype == np.float32 else np.float64
        return arr.astype(dtype, copy=False)

    def _du_lieu(self, x: Vector) -> tuple[Matrix, Vector]:
        """Tra ve ma tran A va sai so e cung kieu so voi x."""
        x = self._vector(x)
        if x.dtype == self.np_dtype:
            a, x_star = self.A, self.x_star
        else:
            a = self._A_64.astype(x.dtype, copy=False)
            x_star = self._x_star_64.astype(x.dtype, copy=False)

        # e = x - x_star
        e = x - x_star
        return a, e

    def loss(self, x: Vector) -> float:
        """Tinh gia tri ham muc tieu tai x theo dang dich tam."""
        a, e = self._du_lieu(x)
        # v = A e
        v = a @ e
        # f(x) = (1/2) e^T v = (1/2) e^T A e
        return 0.5 * float(np.dot(e, v))

    def grad(self, x: Vector) -> Vector:
        """Tinh gradient tai x cho GD va Armijo."""
        a, e = self._du_lieu(x)

        # grad f(x) = A e = A (x - x_star)
        return a @ e

    def hessian(self, x: Vector | None = None) -> Matrix:
        """Tra ve ban sao Hessian, khong phu thuoc vi tri cua x."""
        dtype = self.np_dtype if x is None else self._vector(x).dtype

        # H(x) = A
        return self._A_64.astype(dtype, copy=True)

    def reference_solution(self) -> Vector:
        """Tra ve ban sao nghiem doi chung theo kieu so cua bai toan."""
        # x_ref = x_star
        return self.x_star.copy()

    def reference_details(self) -> dict[str, float | Vector]:
        """Tra ve doi chung float64, hai tri rieng bien va nguong on dinh GD."""
        # GD hoi tu voi moi x0 khi 0 < alpha < alpha_crit = 2 / L
        alpha_crit = 2.0 / self.L_val
        return {
            # x_ref = x_star
            "x_ref": self._x_star_64.copy(),
            # f(x_star) = 0
            "f_ref": 0.0,
            # ||grad f(x_star)||_2 = 0
            "grad_norm_ref": 0.0,
            "L": self.L_val,
            "mu": self.mu_val,
            "kappa": self.kappa_val,
            "theoretical_gd_threshold": alpha_crit,
            "solver_discrepancy": self._solver_discrepancy,
        }

    def lipschitz_constant(self) -> float:
        """Tra ve hang so Lipschitz cua gradient."""
        # L = lambda_max(A)
        return self.L_val

    def condition_number(self) -> float:
        """Tra ve so dieu kien cua Hessian theo chuan 2."""
        # kappa = lambda_max(A) / lambda_min(A) = L / mu
        return self.kappa_val
