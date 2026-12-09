import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

FEATURE_NAMES = [
    "motor_precision",
    "focus",
    "memory",
    "reaction",
    "noise_gap",        # فرق الضوضاء بين المكان وتحمل المرشح
    "light_gap",        # فرق الإضاءة
    "pace_pressure",    # ضغط سرعة العمل
    "verbal_load"       # عبء التعليمات الشفهية
]

class DigitalTwinAIEngine:
    def __init__(self):
        self.match_model = GradientBoostingRegressor(
            n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42
        )
        self.retention_model = LogisticRegression(random_state=42)
        self.baseline_vector = None
        self._train_initial_models()

    def _train_initial_models(self):
        """
        توليد بيانات تدريب محاكاة واقعية (600 سجل) مبنية على قواعد أخصائيي التخاطب والعلاج الوظيفي
        لتدريب نماذج Gradient Boosting و Logistic Regression وحل مشكلة البداية الباردة (Cold-Start).
        """
        rng = np.random.default_rng(42)
        n = 600

        motor = rng.uniform(35, 98, n)
        focus = rng.uniform(35, 98, n)
        memory = rng.uniform(35, 98, n)
        reaction = rng.uniform(35, 98, n)
        noise_gap = rng.uniform(0, 35, n)
        light_gap = rng.uniform(0, 300, n)
        pace_pressure = rng.integers(0, 2, n)
        verbal_load = rng.integers(0, 2, n)

        X_match = np.column_stack([
            motor, focus, memory, reaction,
            noise_gap, light_gap, pace_pressure, verbal_load
        ])

        y_match = (
            0.26 * motor
            + 0.28 * focus
            + 0.22 * memory
            + 0.18 * reaction
            - 0.65 * noise_gap
            - 0.03 * light_gap
            - 9.5 * pace_pressure
            - 7.0 * verbal_load
            + 12.0
            + rng.normal(0, 1.8, n)
        )
        y_match = np.clip(y_match, 30.0, 99.0)

        self.match_model.fit(X_match, y_match)
        self.baseline_vector = np.mean(X_match, axis=0, keepdims=True)

        # تدريب نموذج التنبؤ بخطر الاستقالة (Logistic Regression Retention Risk)
        avg_emp = rng.uniform(1.0, 3.0, n)
        avg_mgr = rng.uniform(1.0, 3.0, n)
        dip_days = rng.integers(0, 6, n)
        trend = rng.uniform(-1.5, 1.0, n)
        friction_cnt = rng.integers(0, 5, n)

        X_ret = np.column_stack([avg_emp, avg_mgr, dip_days, trend, friction_cnt])
        logits = (
            -2.2 * (avg_emp - 2.0)
            - 1.6 * (avg_mgr - 2.0)
            + 0.95 * dip_days
            - 1.3 * trend
            + 0.55 * friction_cnt
            - 1.2
        )
        probs = 1 / (1 + np.exp(-logits))
        y_quit = (probs > 0.5).astype(int)

        self.retention_model.fit(X_ret, y_quit)

    def build_feature_vector(self, candidate, workplace, adapted: bool = False):
        comfort_db = 52.0 + (candidate.noise_tolerance_score * 0.28)
        raw_noise_gap = max(0.0, workplace.noise_db - comfort_db)

        comfort_lux = 420.0 + (candidate.light_tolerance_score * 3.5)
        raw_light_gap = max(0.0, workplace.light_lux - comfort_lux)

        pace_pressure = 1.0 if (workplace.task_pace == "Fast" and candidate.reaction_score < 72) else 0.0
        verbal_load = 1.0 if (workplace.instruction_mode == "Verbal" and candidate.memory_score < 75) else 0.0

        if adapted:
            raw_noise_gap *= 0.15
            raw_light_gap *= 0.20
            pace_pressure = 0.0
            verbal_load = 0.0

        return np.array([[
            candidate.motor_precision_score,
            candidate.focus_score,
            candidate.memory_score,
            candidate.reaction_score,
            raw_noise_gap,
            raw_light_gap,
            pace_pressure,
            verbal_load
        ]])

    def _compute_shap_contributions(self, x_raw, raw_score):
        """
        حساب مساهمة كل متغير (SHAP-style Marginal Feature Attribution) مباشرة من النموذج
        ومتوافق مع جميع إصدارات بايثون (بما فيها Python 3.14) دون الحاجة لمكتبات C++ خارجية.
        """
        contributions = []
        for i in range(x_raw.shape[1]):
            x_without_i = x_raw.copy()
            x_without_i[0, i] = self.baseline_vector[0, i]
            pred_without_i = float(self.match_model.predict(x_without_i)[0])
            contributions.append(raw_score - pred_without_i)
        return contributions

    def predict_match_with_shap(self, candidate, workplace):
        x_raw = self.build_feature_vector(candidate, workplace, adapted=False)
        x_adapted = self.build_feature_vector(candidate, workplace, adapted=True)

        raw_pred = float(self.match_model.predict(x_raw)[0])
        raw_score = float(np.clip(raw_pred, 32.0, 99.0))
        adapted_score = float(np.clip(self.match_model.predict(x_adapted)[0], raw_score, 99.0))

        shap_vals = self._compute_shap_contributions(x_raw, raw_pred)

        labels_map = {
            "motor_precision": "Fine-Motor Precision",
            "focus": "Sustained Attention & Focus",
            "memory": "Working Sequence Memory",
            "reaction": "Response Speed",
            "noise_gap": f"Workspace Noise ({workplace.noise_db:.0f} dB vs Comfort)",
            "light_gap": f"Lighting Glare ({workplace.light_lux:.0f} lx)",
            "pace_pressure": f"Task Pace ({workplace.task_pace})",
            "verbal_load": f"Instructions ({workplace.instruction_mode})"
        }

        shap_breakdown = []
        explanations = []
        for fname, val in zip(FEATURE_NAMES, shap_vals):
            impact = round(float(val), 2)
            shap_breakdown.append({
                "feature": labels_map[fname],
                "shap_impact": impact
            })
            if impact >= 1.5:
                explanations.append(f"+ [SHAP +{impact:.1f}] {labels_map[fname]} boosts role compatibility.")
            elif impact <= -1.2:
                explanations.append(f"- [SHAP {impact:.1f}] {labels_map[fname]} creates workplace friction.")

        shap_breakdown.sort(key=lambda item: abs(item["shap_impact"]), reverse=True)
        if not explanations:
            explanations.append("+ [SHAP Balanced] Candidate capabilities align steadily with role demands.")

        return round(raw_score, 1), round(adapted_score, 1), explanations, shap_breakdown[:5]

    def predict_retention_risk(self, logs):
        if not logs:
            return 12.0, "Low Risk (New Placement)"

        emp_scores = [l.employee_emoji for l in logs]
        mgr_scores = [l.manager_emoji for l in logs]

        avg_emp = float(np.mean(emp_scores[-5:]))
        avg_mgr = float(np.mean(mgr_scores[-5:]))

        dip_days = 0
        for l in reversed(logs):
            if min(l.employee_emoji, l.manager_emoji) <= 2:
                dip_days += 1
            else:
                break

        trend = float(emp_scores[-1] - emp_scores[0]) if len(emp_scores) >= 2 else 0.0
        friction_cnt = sum(1 for l in logs[-5:] if l.friction_tag and l.friction_tag != "None")

        x_ret = np.array([[avg_emp, avg_mgr, dip_days, trend, friction_cnt]])
        risk_prob = float(self.retention_model.predict_proba(x_ret)[0][1]) * 100.0
        risk_pct = round(risk_prob, 1)

        if risk_pct >= 65:
            label = "High Resignation Risk"
        elif risk_pct >= 35:
            label = "Moderate Friction Risk"
        else:
            label = "Stable Retention"

        return risk_pct, label

ai_engine = DigitalTwinAIEngine()