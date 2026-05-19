import numpy as np
from typing import List, Callable, Dict, Any

def sphere(x: np.ndarray) -> float:
    """
    دالة كرة (Sphere function)
    الحد الأدنى العالمي: f(0,...,0) = 0
    """
    return np.sum(x**2)

def rosenbrock(x: np.ndarray) -> float:
    """
    دالة روزنبروك (Rosenbrock function)
    الحد الأدنى العالمي: f(1,...,1) = 0
    """
    return np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (x[:-1] - 1)**2)

def rastrigin(x: np.ndarray) -> float:
    """
    دالة راستريجين (Rastrigin function)
    الحد الأدنى العالمي: f(0,...,0) = 0
    """
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

def ackley(x: np.ndarray) -> float:
    """
    دالة أكلي (Ackley function)
    الحد الأدنى العالمي: f(0,...,0) = 0
    """
    a = 20
    b = 0.2
    c = 2 * np.pi
    
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(c * x))
    
    term1 = -a * np.exp(-b * np.sqrt(sum1 / len(x)))
    term2 = -np.exp(sum2 / len(x))
    
    return term1 + term2 + a + np.exp(1)

def griewank(x: np.ndarray) -> float:
    """
    دالة جريوانك (Griewank function)
    الحد الأدنى العالمي: f(0,...,0) = 0
    """
    sum_part = np.sum(x**2) / 4000
    prod_part = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
    
    return 1 + sum_part - prod_part

# قائمة بجميع دوال الاختبار
test_functions = {
    'sphere': sphere,
    'rosenbrock': rosenbrock,
    'rastrigin': rastrigin,
    'ackley': ackley,
    'griewank': griewank
}

def get_function_bounds(func_name: str, dim: int) -> tuple:
    """
    الحصول على حدود البحث لدالة معينة
    
    المعلمات:
        func_name: اسم الدالة
        dim: أبعاد مساحة البحث
        
    العوائد:
        tuple: (الحد الأدنى، الحد الأعلى)
    """
    bounds = {
        'sphere': (-100, 100),
        'rosenbrock': (-5, 10),
        'rastrigin': (-5.12, 5.12),
        'ackley': (-32.768, 32.768),
        'griewank': (-600, 600)
    }
    
    lb, ub = bounds.get(func_name, (-100, 100))
    return np.ones(dim) * lb, np.ones(dim) * ub
