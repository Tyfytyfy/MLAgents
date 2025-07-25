from agents.data_agent import DataAgent
from agents.target_agent import TargetAgent
from agents.feature_agent import FeatureAgent
from agents.code_generator_agent import CodeGeneratorAgent
from agents.code_executor_agent import CodeExecutorAgent
from agents.validation_agent import ValidationAgent
from agents.improvement_agent import ImprovementAgent
from agents.explanation_agent import ExplanationAgent


class MLPipelineOrchestrator:
    def __init__(self):
        # inicjalizacja wszystkich agentów
        self.data_agent = DataAgent()
        self.target_agent = TargetAgent()
        self.feature_agent = FeatureAgent()
        self.code_generator_agent = CodeGeneratorAgent()
        self.code_executor_agent = CodeExecutorAgent()
        self.validation_agent = ValidationAgent()
        self.improvement_agent = ImprovementAgent()
        self.explanation_agent = ExplanationAgent()

    def run_pipeline(self, data, user_requirements=None):
        """
        główna pętla ML pipeline:
        1. Data Agent analizuje dane
        2. Target Agent określa zmienną docelową
        3. Feature Agent planuje feature engineering
        4. Code Generator tworzy kod ML
        5. Code Executor uruchamia kod
        6. Validation Agent sprawdza wyniki
        7. Improvement Agent (jeśli potrzebne poprawki)
        8. Explanation Agent generuje wyjaśnienia
        """

        # Krok 1: analiza danych
        data_profile = self.data_agent.analyze_data(data)

        # Krok 2: analiza target variable
        target_info = self.target_agent.determine_target(data, data_profile, user_requirements)

        # Krok 3: feature engineering plan
        feature_plan = self.feature_agent.create_feature_plan(data_profile, target_info)

        # Krok 4: generowanie kodu ML
        ml_code = self.code_generator_agent.generate_pipeline_code(
            data_profile, target_info, feature_plan
        )

        # Krok 5: wykonanie kodu z monitoringiem API
        execution_results = self.code_executor_agent.execute_code(ml_code, data)

        # wyświetlenie usage summary po wykonaniu
        if execution_results.get('api_usage'):
            api_usage = execution_results['api_usage']
            print(f"API Usage - Tokeny: {api_usage['tokens_used']}, "
                  f"Koszt: ${api_usage['cost']:.4f}, "
                  f"Calls: {api_usage['api_calls']}")

            # ostrzeżenie o wysokich kosztach
            if api_usage['cost'] > 1.0:  # $1
                print("Wysokie koszty API")

            if api_usage['rate_limit_hits'] > 0:
                print(f"Rate limit hits: {api_usage['rate_limit_hits']}")

        # sprawdzenie czy egzekucja kodu się udała
        if not execution_results['success']:
            print(f"Błąd wykonania: {execution_results['error']}")
            return self._handle_execution_failure(execution_results)

        # Krok 6-7: pętla walidacji i ulepszeń

        max_improvement_iterations = 3
        current_iteration = 0

        while current_iteration < max_improvement_iterations:
            # Walidacja obecnych wyników
            validation_report = self.validation_agent.validate_model(
                execution_results, target_info, feature_plan
            )

            # jeśli model spełnia wymagania to opuszcza pętlę
            if not validation_report['needs_improvement']:
                print("Model zaakceptowany")
                break

            print(f"Iteracja poprawek {current_iteration + 1}/{max_improvement_iterations}...")

            # Improvement Agent analizuje problemy i generuje poprawki
            improvements = self.improvement_agent.suggest_improvements(
                validation_report, execution_results, current_iteration
            )

            # zastosowanie poprawek - modyfikacja poprzednich etapów
            updated_components = self._apply_improvements(
                improvements, data_profile, target_info, feature_plan
            )

            #generowanie i wykonanie z poprawkami
            if 'feature_plan' in updated_components:
                feature_plan = updated_components['feature_plan']

            if 'code_regenerate' in improvements:
                ml_code = self.code_generator_agent.generate_pipeline_code(
                    data_profile, target_info, feature_plan, improvements
                )

                execution_results = self.code_executor_agent.execute_code(ml_code, data)

            current_iteration += 1

        if current_iteration >= max_improvement_iterations:
            print("osiągnięto maksymalną liczbę iteracji poprawek")

    def _apply_improvements(self, improvements, data_profile, target_info, feature_plan):
        """
        Stosuje poprawki zasugerowane przez Improvement Agent
        może modyfikować feature_plan, target_info, lub wymagać regeneracji kodu
        """

        # poprawki w feature engineering

        # poprawki w modelowaniu - wymagają regeneracji kodu

        # poprawki w preprocessingu
        # Krok 8: generowanie wyjaśnień (po zakończeniu pętli poprawek)
        pass


if __name__ == "__main__":
    import pandas as pd

    # data = pd.read_csv('dane.csv')

    orchestrator = MLPipelineOrchestrator()
    # results = orchestrator.run_pipeline(data)