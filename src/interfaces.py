"""Giao dien lap trinh dung chung cho de tai B3."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


# Kieu du lieu dung chung.
Vector = NDArray[np.floating[Any]]
Matrix = NDArray[np.floating[Any]]

RunStatus = Literal[
    "converged",
    "contracting",
    "oscillating",
    "unresolved",
    "diverged",
    "numerical_failure",
]


# Giao dien ham muc tieu.
@runtime_checkable
class Objective(Protocol):
    """Cac phep tinh ma optimizer duoc su dung."""
    
    def loss(self, x: Vector) -> float:
        """Tinh gia tri ham muc tieu."""
        ...
    
    def grad(self, x: Vector) -> Vector:
        """Tinh gradient tai x."""
        ...
        

# Giao dien bai toan.
@runtime_checkable
class Problem(Objective, Protocol):
    """Giao dien chung cho cac ho bai toan."""
    
    name: str

    def hessian(self, x: Vector) -> Matrix:
        """Tinh ma tran Hessian."""
        ...
        
    def reference_solution(self) -> Vector:
        """Tra ve nghiem tham chieu."""
        ...
    
    def lipschitz_constant(self) -> float:
        """Tra ve hang so hoac can Lipschitz."""
        
    def condition_number(self) -> float:
        """Tra ve so dieu kien."""
        ...
    
    
# Ket qua mot buoc cap nhat.
@dataclass
class StepResult:
    """Ket qua cua mot buoc optimizer."""
    
    x_next: Vector | None
    
    initial_step: float | None = None
    accepted_step: float | None = None
    backtracks: int = 0
    failure_reason: str | None = None
    
    
# Giao dien thuat toan toi uu.
@runtime_checkable
class Optimizer(Protocol):
    """Giao dien chung cua cac thuat toan."""
    
    name: str
    
    def reset(self, x0: Vector) -> None:
        """Khoi tao lai trang htai thuat toan."""
        ...
    
    def step(
        self,
        objective: Objective,
        x: Vector,
        grad: Vector,
        loss: float,
    ) -> StepResult:
        """Thuc hien mot buoc cap nhat nghiem."""
        ...
        
        
# Thong tin tai mot diem lap.
@dataclass
class IterationRecord:
    """Lich su do dac tai diem lap hien tai."""
    
    iteration: int
    loss: float | None
    solution_error: float | None
    gradient_norm: float | None
    
    function_calls: int
    gradient_calls: int
    
    initial_step: float | None = None
    accepted_step: float | None = None
    backtracks: int = 0
    
    
# Ket qua thuc nghiem cuoi cung.
@dataclass
class ExperimentResult:
    """Ket qua cua mot luot thuc nghiem."""
    x_final: Vector

    loss_final: float | None
    solution_error: float | None
    objective_gap: float | None
    gradient_norm: float | None

    iterations: int
    function_calls: int
    gradient_calls: int

    elapsed_time: float
    memory_bytes: int | None

    status: RunStatus
    history: list[IterationRecord]
    
    run_id: str
    seed: int
    owner: str

    absolute_error: float | None = None
    relative_error: float | None = None
    failure_reason: str | None = None
    