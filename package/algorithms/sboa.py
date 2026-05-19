import numpy as np
from typing import Callable, List, Tuple, Dict, Any, Optional

class SecretaryBirdOptimization:
    """
    تنفيذ خوارزمية تحسين طائر السكرتير (Secretary Bird Optimization Algorithm - SBOA)
    
    المراجع:
    Fu, Y., Liu, D., Chen, J. et al. 
    Secretary bird optimization algorithm: a new metaheuristic for solving global optimization problems. 
    Artif Intell Rev (2024). https://doi.org/10.1007/s10462-024-10729-y
    """
    
    def __init__(self, 
                 objective_function: Callable[[np.ndarray], float],
                 dim: int,
                 lb: np.ndarray,
                 ub: np.ndarray,
                 population_size: int = 30,
                 max_iter: int = 500,
                 p: float = 0.3,
                 beta: float = 1.5):
        """
        تهيئة خوارزمية تحسين طائر السكرتير
        
        المعلمات:
            objective_function: دالة الهدف المراد تحسينها
            dim: أبعاد مساحة البحث
            lb: الحدود الدنيا لمساحة البحث
            ub: الحدود العليا لمساحة البحث
            population_size: حجم السكان (عدد طيور السكرتير)
            max_iter: الحد الأقصى لعدد التكرارات
            p: احتمال الهروب من المفترسات
            beta: معامل ليفي فلايت
        """
        self.objective_function = objective_function
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.population_size = population_size
        self.max_iter = max_iter
        self.p = p
        self.beta = beta
        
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
    
    def levy_flight(self) -> np.ndarray:
        """
        توليد خطوة ليفي فلايت
        
        العوائد:
            مصفوفة تمثل خطوة ليفي فلايت
        """
        # تنفيذ ليفي فلايت باستخدام توزيع مانتيغنا
        sigma1 = np.power(
            (np.math.gamma(1 + self.beta) * np.sin(np.pi * self.beta / 2)) /
            (np.math.gamma((1 + self.beta) / 2) * self.beta * np.power(2, (self.beta - 1) / 2)),
            1 / self.beta
        )
        sigma2 = 1
        
        u = np.random.normal(0, sigma1, self.dim)
        v = np.random.normal(0, sigma2, self.dim)
        
        step = u / np.power(np.abs(v), 1 / self.beta)
        
        return step
    
    def update_position(self, current_iter: int) -> None:
        """
        تحديث مواقع طيور السكرتير
        
        المعلمات:
            current_iter: رقم التكرار الحالي
        """
        # حساب معامل a الذي ينخفض خطياً من 2 إلى 0
        a = 2 - current_iter * (2 / self.max_iter)
        
        for i in range(self.population_size):
            r = np.random.random()
            
            if r < self.p:  # مرحلة الاستكشاف: صيد الثعابين
                # اختيار طائر سكرتير عشوائي آخر
                j = np.random.randint(0, self.population_size)
                while j == i:
                    j = np.random.randint(0, self.population_size)
                
                # تحديث الموقع باستخدام ليفي فلايت
                levy_step = self.levy_flight()
                new_position = self.positions[i, :] + a * levy_step * (self.positions[j, :] - self.positions[i, :])
            
            else:  # مرحلة الاستغلال: الهروب من المفترسات
                r1 = np.random.random()
                r2 = np.random.random()
                
                A = 2 * a * r1 - a  # معامل A
                C = 2 * r2  # معامل C
                
                D = np.abs(C * self.best_position - self.positions[i, :])
                new_position = self.best_position - A * D
            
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
            # تحديث مواقع طيور السكرتير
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
            'p': self.p,
            'beta': self.beta
        }
    
    def set_parameters(self, parameters: Dict[str, Any]) -> None:
        """
        تعيين معلمات الخوارزمية
        
        المعلمات:
            parameters: قاموس يحتوي على المعلمات المراد تعيينها
        """
        if 'population_size' in parameters:
            self.population_size = parameters['population_size']
        if 'p' in parameters:
            self.p = parameters['p']
        if 'beta' in parameters:
            self.beta = parameters['beta']
