"""Kiem thu giao dien lap trinh dung chung."""

import numpy as np
from src.interfaces import(
    Objective, Problem, Optimizer, StepResult, IterationRecord, ExperimentResult,
)


# Doi tuong gia lap phuc vu kiem thu.
class MockProblem:
    """Bai toan nho f(x) = 0.5 * ||x||^2."""
    
    name = "mock_problem"
    
    def loss(self, x):
        return float(0.5 * np.dot(x, x))
    
    def grad(self, x):
        return x.copy()
    
    def hessian(self, x):
        return np.eye(x.size, dtype=x.dtype)
    
    def reference_solution(self):
        return np.zeros(2)
    
    def lipschitz_constant(self):
        return 1.0
    
    def condition_number(self):
        return 1.0
    
    
class MockOptimizer:
    """Optimizer gia lap, chua thuc hien toi uu."""
    
    name = "mock_optimizer"
    
    def reset(self, x0):
        self.initial_point = x0.copy()
    
    def step(self, objective, x, grad, loss):
        return StepResult(x_next=x.copy())
    
    
# Test 1: Giao dien Problem.
def test_problem_interface():
    problem = MockProblem()
    assert isinstance(problem, Objective)
    assert isinstance(problem, Problem)
    assert not isinstance(object(), Problem)
    
    
# Test 2: Gia tri ham muc tieu va gradient.
def test_problem_values():
    problem = MockProblem()
    x = np.array([3.0, 4.0])
    assert problem.loss(x) == 12.5
    np.testing.assert_array_equal(problem.grad(x), x)
    np.testing.assert_array_equal(problem.hessian(x), np.eye(2))
    
    
# Test 3: Giao dien Optimizer
def test_optimizer_interface():
    assert isinstance(MockOptimizer(), Optimizer)
    assert not isinstance(object(), Optimizer)
    
    
# Test 4: Ket qua mot buoc cap nhat.
def test_optimizer_step():
    problem = MockProblem()
    optimizer = MockOptimizer()
    
    for dtype in (np.float32, np.float64):
        x0 = np.array([3.0, 4.0], dtype=dtype)
        optimizer.reset(x0)
        result = optimizer.step(problem, x0, problem.grad(x0), problem.loss(x0))
        
        assert isinstance(result, StepResult)
        assert result.x_next is not None
        assert result.x_next.dtype == x0.dtype

        np.testing.assert_array_equal(result.x_next, x0)
        assert result.failure_reason is None

        
# Test 5: Reset khong lam thay doi x0.
def test_reset_does_not_modify_input():
    optimizer = MockOptimizer()
    x0 = np.array([3.0, 4.0])
    optimizer.reset(x0)
    optimizer.initial_point[0] = 99.0
    
    np.testing.assert_array_equal(x0, [3.0, 4.0])
    
    
# Test 6: Truong hop cap nhat that bai.
def test_step_failure():
    result = StepResult(
        x_next=None,
        failure_reason="line_search_failed",
    )
    assert result.x_next is None
    assert (result.failure_reason == "line_search_failed")
    
    
# Test 7: Cau truc ket qua thuc hien.
def test_experiment_result():
    x0 = np.array([0.0, 0.0])
    record = IterationRecord(
        iteration=0,
        loss=0.0,
        solution_error=0.0,
        gradient_norm=0.0,
        function_calls=1,
        gradient_calls=1,
    )
    result = ExperimentResult(
        x_final=x0,
        loss_final=0.0,
        solution_error=0.0,
        objective_gap=0.0,
        gradient_norm=0.0,
        iterations=0,
        function_calls=1,
        gradient_calls=1,
        elapsed_time=0.0,
        memory_bytes=0,
        status="converged",
        history=[record],
        run_id="test-run",
        seed=11,
        owner="TV4",
        absolute_error=0.0,
        relative_error=None,
    )
    assert result.status == "converged"
    assert result.history[0].iteration == 0
    assert result.relative_error is None
