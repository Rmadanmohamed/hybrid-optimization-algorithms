import numpy as np
from typing import Callable, List, Tuple, Dict, Any, Optional

class HippopotamusOptimization:
    """
    تنفيذ خوارزمية تحسين فرس النهر (Hippopotamus Optimization - HO)
    
    المراجع:
    Amiri, M.H., Hashjin, N.M., Montazeri, M. et al. 
    Hippopotamus optimization algorithm: a novel nature-inspired optimization algorithm. 
    Sci Rep 14, 4910 (2024). https://doi.org/10.1038/s41598-024-54910-3
    """
    
    def __init__(self, 
                 objective_function: Callable[[np.ndarray], float],
                 dim: int,
                 lb: np.ndarray,
                 ub: np.ndarray,
                 population_size: int = 30,
                 max_iter: int = 500,
                 a1: float = 2.0,
                 a2: float = 1.0):
        """
        تهيئة خوارزمية تحسين فرس النهر
        
        المعلمات:
            objective_function: دالة الهدف المراد تحسينها
            dim: أبعاد مساحة البحث
            lb: الحدود الدنيا لمساحة البحث
            ub: الحدود العليا لمساحة البحث
            population_size: حجم السكان (عدد فرس النهر)
            max_iter: الحد الأقصى لعدد التكرارات
            a1: معامل تحديث الموقع
            a2: معامل الدفاع
        """
        self.objective_function = objective_function
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.population_size = population_size
        self.max_iter = max_iter
        self.a1 = a1
        self.a2 = a2
        
        # معلمات إضافية
        self.positions = None
        self.fitness = None
        self.best_position = None
        self.best_fitness = float('inf')
        self.convergence_curve = []
        
    def initialize(self) -> None:
        """تهيئة مواقع السكان بشكل عشوائي"""
        # تهيئة مواقع السكان بشكل عشوائي ضمن الحدود
        self.positions = np.zeros((self.population_size, self.dim))
        for i in range(self.dim):
            self.positions[:, i] = np.random.uniform(self.lb[i], self.ub[i], self.population_size)
        
        # حساب اللياقة الأولية
        self.fitness = np.zeros(self.population_size)
        for i in range(self.population_size):
            self.fitness[i] = self.objective_function(self.positions[i, :])
            
            # تحديث أفضل حل
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_position = self.positions[i, :].copy()
    
    def update_position(self, current_iter: int) -> None:
        """
        تحديث مواقع فرس النهر
        
        المعلمات:
            current_iter: رقم التكرار الحالي
        """
        # حساب معامل a الذي ينخفض خطياً من a1 إلى 0
        a = self.a1 - current_iter * (self.a1 / self.max_iter)
        
        for i in range(self.population_size):
            # المرحلة 1: تحديث الموقع في النهر أو البركة
            r1 = np.random.random()  # عدد عشوائي بين 0 و 1
            
            if r1 < 0.33:  # تحديث الموقع بناءً على أفضل حل
                r = np.random.random()
                A = 2 * a * r - a  # معامل A
                
                new_position = self.best_position + A * (self.best_position - self.positions[i, :])
            
            elif r1 < 0.66:  # المرحلة 2: استراتيجية الدفاع
                # اختيار فرس نهر عشوائي آخر
                j = np.random.randint(0, self.population_size)
                while j == i:
                    j = np.random.randint(0, self.population_size)
                
                r = np.random.random()
                A = 2 * self.a2 * r - self.a2  # معامل A للدفاع
                
                new_position = self.positions[j, :] + A * (self.positions[j, :] - self.positions[i, :])
            
            else:  # المرحلة 3: التهرب من المفترسات
                new_position = self.positions[i, :] + np.random.normal(0, 1, self.dim) * 0.1
            
            # التحقق من الحدود
            for j in range(self.dim):
                new_position[j] = np.clip(new_position[j], self.lb[j], self.ub[j])
            
            # تقييم الموقع الجديد
            new_fitness = self.objective_function(new_position)
            
            # تحديث الموقع إذا كان أفضل
            if new_fitness < self.fitness[i]:
                self.positions[i, :] = new_position
                self.fitness[i] = new_fitness
                
                # تحديث أفضل حل
                if new_fitness < self.best_fitness:
                    self.best_fitness = new_fitness
                    self.best_position = new_position.copy()
    
    def optimize(self) -> Dict[str, Any]:
        """
        تنفيذ عملية التحسين
        
        العوائد:
            قاموس يحتوي على نتائج التحسين
        """
        # تهيئة السكان
        self.initialize()
        
        # حلقة التحسين الرئيسية
        for t in range(self.max_iter):
            # تحديث مواقع فرس النهر
            self.update_position(t)
            
            # تسجيل منحنى التقارب
            self.convergence_curve.append(self.best_fitness)
        
        # إعداد النتائج
        results = {
            'best_position': self.best_position,
            'best_fitness': self.best_fitness,
            'convergence_curve': self.convergence_curve
        }
        
        return results
    
    def get_parameters(self) -> Dict[str, Any]:
        """
        الحصول على معلمات الخوارزمية الحالية
        
        العوائد:
            قاموس يحتوي على معلمات الخوارزمية
        """
        return {
            'population_size': self.population_size,
            'a1': self.a1,
            'a2': self.a2
        }
    
    def set_parameters(self, parameters: Dict[str, Any]) -> None:
        """
        تعيين معلمات الخوارزمية
        
        المعلمات:
            parameters: قاموس يحتوي على المعلمات المراد تعيينها
        """
        if 'population_size' in parameters:
            self.population_size = parameters['population_size']
        if 'a1' in parameters:
            self.a1 = parameters['a1']
        if 'a2' in parameters:
            self.a2 = parameters['a2']
