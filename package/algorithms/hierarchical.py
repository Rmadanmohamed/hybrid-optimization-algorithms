import numpy as np
from typing import Callable, List, Tuple, Dict, Any, Optional
from .ho import HippopotamusOptimization
from .sboa import SecretaryBirdOptimization

class HierarchicalOptimization:
    """
    تنفيذ نهج هرمي لتحسين خوارزمية فرس النهر (HO) باستخدام خوارزمية طائر السكرتير (SBOA)
    
    في هذا النهج، تُستخدم خوارزمية SBOA لتحسين معلمات خوارزمية HO، ثم تُستخدم خوارزمية HO المُحسّنة
    لحل مشكلة التحسين الأساسية.
    """
    
    def __init__(self, 
                 objective_function: Callable[[np.ndarray], float],
                 dim: int,
                 lb: np.ndarray,
                 ub: np.ndarray,
                 ho_max_iter: int = 200,
                 sboa_max_iter: int = 30,
                 sboa_population_size: int = 10,
                 ho_param_ranges: Dict[str, Tuple[float, float]] = None):
        """
        تهيئة النهج الهرمي للتحسين
        
        المعلمات:
            objective_function: دالة الهدف المراد تحسينها
            dim: أبعاد مساحة البحث
            lb: الحدود الدنيا لمساحة البحث
            ub: الحدود العليا لمساحة البحث
            ho_max_iter: الحد الأقصى لعدد تكرارات خوارزمية HO
            sboa_max_iter: الحد الأقصى لعدد تكرارات خوارزمية SBOA
            sboa_population_size: حجم سكان خوارزمية SBOA
            ho_param_ranges: نطاقات معلمات خوارزمية HO المراد تحسينها
        """
        self.objective_function = objective_function
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.ho_max_iter = ho_max_iter
        self.sboa_max_iter = sboa_max_iter
        self.sboa_population_size = sboa_population_size
        
        # تعيين نطاقات معلمات HO الافتراضية إذا لم يتم توفيرها
        if ho_param_ranges is None:
            self.ho_param_ranges = {
                'population_size': (10, 50),
                'a1': (1.0, 3.0),
                'a2': (0.5, 2.0)
            }
        else:
            self.ho_param_ranges = ho_param_ranges
        
        # معلمات إضافية
        self.best_ho_params = None
        self.best_ho_fitness = float('inf')
        self.best_position = None
        self.best_fitness = float('inf')
        self.convergence_curve = []
        self.ho_convergence_curve = []
    
    def ho_param_objective(self, params: np.ndarray) -> float:
        """
        دالة الهدف لتحسين معلمات خوارزمية HO
        
        المعلمات:
            params: مصفوفة تمثل معلمات خوارزمية HO
            
        العوائد:
            قيمة اللياقة (كلما كانت أقل كان أفضل)
        """
        # تحويل المصفوفة إلى قاموس معلمات
        param_keys = list(self.ho_param_ranges.keys())
        ho_params = {}
        
        for i, key in enumerate(param_keys):
            # تحويل القيمة إلى النطاق المناسب
            min_val, max_val = self.ho_param_ranges[key]
            if key == 'population_size':
                # تقريب حجم السكان إلى عدد صحيح
                ho_params[key] = int(np.round(min_val + params[i] * (max_val - min_val)))
            else:
                ho_params[key] = min_val + params[i] * (max_val - min_val)
        
        # إنشاء نموذج HO بالمعلمات المحددة
        ho = HippopotamusOptimization(
            objective_function=self.objective_function,
            dim=self.dim,
            lb=self.lb,
            ub=self.ub,
            max_iter=self.ho_max_iter,
            **ho_params
        )
        
        # تنفيذ التحسين باستخدام HO
        results = ho.optimize()
        
        # إرجاع أفضل قيمة لياقة تم الحصول عليها
        return results['best_fitness']
    
    def optimize(self) -> Dict[str, Any]:
        """
        تنفيذ عملية التحسين الهرمي
        
        العوائد:
            قاموس يحتوي على نتائج التحسين
        """
        # المرحلة 1: تحسين معلمات خوارزمية HO باستخدام SBOA
        
        # تحديد أبعاد مساحة البحث لمعلمات HO
        param_dim = len(self.ho_param_ranges)
        
        # تحديد الحدود الدنيا والعليا (0-1 لكل معلمة، سيتم تحويلها لاحقاً)
        param_lb = np.zeros(param_dim)
        param_ub = np.ones(param_dim)
        
        # إنشاء نموذج SBOA لتحسين معلمات HO
        sboa = SecretaryBirdOptimization(
            objective_function=self.ho_param_objective,
            dim=param_dim,
            lb=param_lb,
            ub=param_ub,
            population_size=self.sboa_population_size,
            max_iter=self.sboa_max_iter
        )
        
        # تنفيذ التحسين باستخدام SBOA
        sboa_results = sboa.optimize()
        
        # استخراج أفضل معلمات HO
        best_param_vector = sboa_results['best_position']
        
        # تحويل المصفوفة إلى قاموس معلمات
        param_keys = list(self.ho_param_ranges.keys())
        best_ho_params = {}
        
        for i, key in enumerate(param_keys):
            # تحويل القيمة إلى النطاق المناسب
            min_val, max_val = self.ho_param_ranges[key]
            if key == 'population_size':
                # تقريب حجم السكان إلى عدد صحيح
                best_ho_params[key] = int(np.round(min_val + best_param_vector[i] * (max_val - min_val)))
            else:
                best_ho_params[key] = min_val + best_param_vector[i] * (max_val - min_val)
        
        self.best_ho_params = best_ho_params
        self.best_ho_fitness = sboa_results['best_fitness']
        
        # المرحلة 2: استخدام خوارزمية HO المُحسّنة لحل مشكلة التحسين الأساسية
        
        # إنشاء نموذج HO بأفضل المعلمات
        ho = HippopotamusOptimization(
            objective_function=self.objective_function,
            dim=self.dim,
            lb=self.lb,
            ub=self.ub,
            max_iter=self.ho_max_iter,
            **best_ho_params
        )
        
        # تنفيذ التحسين باستخدام HO
        ho_results = ho.optimize()
        
        # تخزين النتائج
        self.best_position = ho_results['best_position']
        self.best_fitness = ho_results['best_fitness']
        self.ho_convergence_curve = ho_results['convergence_curve']
        
        # إعداد النتائج النهائية
        results = {
            'best_position': self.best_position,
            'best_fitness': self.best_fitness,
            'best_ho_params': self.best_ho_params,
            'best_ho_fitness': self.best_ho_fitness,
            'ho_convergence_curve': self.ho_convergence_curve
        }
        
        return results
