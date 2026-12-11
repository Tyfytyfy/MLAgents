from datetime import timedelta
from typing import TypedDict, List, Annotated, Optional, Dict, Any

from langgraph.graph import add_messages


class DataAnalysisMessage(TypedDict):
    role: str
    content: str
    type: str
    data_profile: str
    columns: List[str]
    data_types: str
    missing_data: str
    outliers_info: str
    data_length: int


class TargetAnalysisMessage(TypedDict):
    role: str
    content: str
    type: str
    target_variable: str
    problem_type: str
    target_analysis: str


class FeatureEngineeringMessage(TypedDict):
    role: str
    content: str
    type: str
    feature_plan: str
    preprocessing_steps: List[str]
    encoding_method: str
    scaling_method: str
    features_to_drop: List[str]


class CodeGenerationMessage(TypedDict):
    role: str
    content: str
    type: str
    generated_code: str
    pipeline_code: str
    model_code: str
    hyperparameters: dict


class CodeExecutionMessage(TypedDict):
    role: str
    content: str
    type: str
    execution_status: str
    model_metrics: dict
    execution_logs: str
    error_details: str
    saved_model_path: str
    feature_importance: dict


class ValidationMessage(TypedDict):
    role: str
    content: str
    type: str
    validation_status: str
    model_assessment: str
    improvement_suggestions: List[str]
    performance_analysis: dict
    requirements_met: dict


class ExplanationMessage(TypedDict):
    role: str
    content: str
    type: str
    feature_importance: dict
    model_explanation: str
    domain_validation: str


class ImprovementMessage(TypedDict):
    role: str
    content: str
    type: str
    improvement_plan: str
    root_cause_analysis: str
    recommended_actions: List[str]
    restart_point: str
    change_focus: str


class SolutionSnapshot(TypedDict):
    iteration: int
    accuracy: float
    model_metrics: Dict[str, Any]
    data_analysis: Dict[str, Any]
    target_analysis: Dict[str, Any]
    feature_engineering: Dict[str, Any]
    generated_code: str
    status: str
    timestamp: str


class SourceResult(TypedDict):
    url: str
    title: str
    snippet: str


class ResearchResult(TypedDict):
    question: str
    sources: List[SourceResult]
    search_status: str
    error: Optional[str]


class MLState(TypedDict):
    data_file_path: str
    target_column: Optional[str]
    column_meanings: Optional[dict]   # z opisu zbioru, np. V5 = Pixels_Areas   # znana z konfiguracji zbioru; rozstrzyga nad zgadywaniem LLM-a
    data_summary: dict
    messages: Annotated[list, add_messages]
    iteration_count: int
    max_iterations: int
    max_debug_attempts: int
    improvement_history: List[str]
    data_analysis: dict
    target_analysis: dict
    optimization_config: dict
    feature_engineering: dict
    user_objective: str
    solution_history: List[SolutionSnapshot]
    current_best_solution: Optional[SolutionSnapshot]
    change_focus: Optional[str]
    execution_time: Optional[timedelta]
    total_tokens: Optional[int]
    # True: osiagniecie celu nie konczy przebiegu (stala liczba iteracji, badania wykonawcy)
    ignore_stop_target: Optional[bool]
    dataset_description: Optional[str]
    feature_importance: Optional[dict]
    validation_questions: Optional[dict]
    research_results: Optional[List[ResearchResult]]
    search_validation_results: Optional[dict]
    solutions_base_dir: Optional[str]
    dataset_name: Optional[str]
    # --- sterowanie pętlą poprawy ---
    controller_name: Optional[str]        # "thompson" (bezkontekstowy) | "lints" (kontekstowy)
    controller_seed: Optional[int]
    controller_state: Optional[dict]      # serializowany stan kontrolera, przenoszony między iteracjami
    dataset_meta: Optional[dict]          # metacechy zbioru, liczone raz przez runnera
    last_context: Optional[list]          # kontekst, w którym wybrano ostatnią strategię
    # --- klucze, które agenci ustawiają, a których BRAKOWAŁO w schemacie ---
    # LangGraph po cichu odrzuca każdy klucz niezadeklarowany w MLState, więc bez tych
    # wpisów nie przenosiły się one między węzłami. Skutki w wersji z pracy mgr:
    #   bandit_state      -> bandyta resetowany po KAŻDEJ iteracji (wybór jednostajnie losowy)
    #   seen_code_hashes  -> detekcja duplikatów nigdy nie działała
    #   debug_count       -> licznik prób debugowania zawsze zerowy
    bandit_state: Optional[dict]
    reward_fn: Optional[str]              # "legacy" | "headroom"
    heuristic_algorithms: list  # rekomendacje target_agent sprzed pomiaru (do analizy)
    current_spec: dict      # specyfikacja wybrana przez model zastępczy
    surrogate_state: dict      # obserwacje lasu (spec -> accuracy)
    surrogate_info: dict      # przewidywanie i niepewność ostatniego wyboru
    surrogate_best: float      # najlepsza zaobserwowana wartość
    surrogate_stagnation: int      # iteracji bez poprawy — próg rozszerzenia przestrzeni
    search_space: dict      # przestrzeń poszukiwań: rdzeń + rozszerzenia LLM
    expansion_mode: str      # off | fixed | llm
    expansion_reasoning: str      # uzasadnienie propozycji
    expansion_rejected: list      # propozycje odrzucone jako nieimportowalne
    analyze_errors: bool       # czy analizowac blad wykonania modelem jezykowym
    last_execution_ok: bool    # czy ostatnie wykonanie dopisalo wynik do historii
    space_extensions: dict      # propozycje LLM-a spoza rdzenia
    tool_usage_summary: dict     # ile wywolan narzedzi i ile decyzji odwolalo sie do wyniku
    working_code: str     # kod roboczy w petli narzedziowej generatora
    trial_log: list            # dziennik prob: odcisk, status, wynik, rozrzut foldow
    feature_relations: dict    # zmierzone zaleznosci cecha-cel i cecha-cecha
    portfolio_results: list    # ranking sondy portfelowej (model, scaler, accuracy)
    portfolio_summary: str     # ten sam ranking sformatowany dla promptu
    enable_portfolio: bool
    portfolio_with_scalers: bool
    no_op_notes: list          # zmiany, które nie zmieniły wyniku ani o bit
    seen_code_hashes: Optional[list]
    duplicate_count: Optional[int]
    max_duplicate_attempts: Optional[int]
    debug_count: Optional[int]
    contract_attempts: Optional[int]
    max_contract_attempts: Optional[int]
    previous_generated_code: Optional[str]
    execution_timeout: Optional[int]      # budżet czasowy na wykonanie kodu (sekundy)
    enforce_contract: Optional[bool]
    contract_detector: Optional[str]     # "regex" (domyslnie) albo "ast": ramie ENF, protokol PAR §6
    controller_prior: Optional[str]
    action_coverage: Optional[bool]   # False = bez gwarantowanej proby kazdej akcji
    eta: Optional[float]              # podloga eksploracji; None = domyslna ETA
    bernoulli_updates: Optional[bool] # aktualizacje Thompsona jako proby 0/1 (zadanie 0.4)
    mask_mode: Optional[str]          # full | feasibility_only | off (zadanie 0.3)
    generator_temperature: Optional[float]  # temperatura generatora kodu (zadanie 0.7, K1a)
    cap_target: Optional[bool]        # przytnij cel do sufitu zbioru
    protocol: Optional[str]           # "cv10" (domyslny) albo "holdout622"
    fingerprint_metrics: Optional[dict]  # odcisk konfiguracji -> metryki jej wykonania (duplikaty)
    executor_fixes: Optional[bool]    # --executor-fixes: strojenie w CV, start od sondy, proby wobec lidera
    snapshot_states: Optional[bool]   # --snapshot-states: zamrozone stany do powtorek (0.5)
    duplicate_check: Optional[str]    # 'executed': duplikatem jest tylko kod, ktory juz dal wynik (WorldCIST)
    replay_index: Optional[int]       # numer zamowienia w powtorce; miesza sie do ziarna
    split_seed: Optional[int]         # ziarno podzialu na test (protokol 6:2:2)
    validation_mode: Optional[str]   # 'threshold' = status z progu, bez LLM; 'llm' = ocena tekstowa   # 'log' = Beta-priory z analysis/priors_from_log.py
    prescreen: Optional[bool]