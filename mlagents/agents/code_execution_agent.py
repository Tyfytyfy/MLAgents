import json
import subprocess
import tempfile
import os
import textwrap
import time
import traceback
import sys
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mlagents.llm import get_llm

from mlagents.agents.debugger_agent import extract_message_data
from mlagents.paths import AGENT_SOLUTIONS_DIR, RESULTS_DIR
from mlagents.control.compliance_log import LOG_NAME as COMPLIANCE_LOG, append_jsonl, log_generation, saved_code
from mlagents.control.enf import ENF_LOG, enf_check

# Wynik kazdej proby na dysku (stan LangGraph ginie po przebiegu): zrodlo p i epsilon z Tw.2
TRIAL_LOG = "trial_log.jsonl"
from mlagents.control.strategy_contract import (STRATEGY_SECTION, contract_feedback,
                                                 config_fingerprint, check_contract,
                                                 extract_section_body)
from mlagents.agent_utils.code_generator_utils import leader_id
from mlagents.state import MLState, CodeExecutionMessage
from mlagents.codegen.evaluation_template import (PROTOCOL_CV10, enforce_evaluation_protocol,
                                                  task_guard_from_data,
                                                  missing_sections, strip_test_lines)
from mlagents.utils.smoke_run import smoke_run
from mlagents.utils.static_check import check_code as check_code_statically

previous_code_hashes = set()
SOLUTIONS_DIR = str(RESULTS_DIR / "generated_solutions")

load_dotenv()


def code_executor_agent_node(state: MLState) -> MLState:
    print(state.get('execution_time'))
    print(state.get('total_tokens'))
    global previous_code_hashes
    start = time.time()
    llm = get_llm("code_execution_agent")
    response = None

    current_iteration = state.get("iteration_count", 0)
    messages = state.get("messages", [])

    SOLUTIONS_DIR = get_solutions_dir(state)

    if current_iteration == 0:
        for old_file in Path(SOLUTIONS_DIR).glob("metrics_iteration_*.json"):
            old_file.unlink()
            print(f"Cleaned old metrics: {old_file.name}")
        for old_file in Path(SOLUTIONS_DIR).glob("code_*.py"):
            old_file.unlink()
            print(f"Cleaned old code: {old_file.name}")
        # w iteracji 0 nie ma zamowionej akcji, wiec log zgodnosci jest jeszcze pusty
        Path(SOLUTIONS_DIR, COMPLIANCE_LOG).unlink(missing_ok=True)
        Path(SOLUTIONS_DIR, TRIAL_LOG).unlink(missing_ok=True)

    code_gen_messages_count = 0
    for m in messages:
        msg_type = ""
        if isinstance(m, dict):
            msg_type = m.get("type", "")
        elif hasattr(m, "additional_kwargs"):
            msg_type = m.additional_kwargs.get("type", "")

        if msg_type == "code_generation":
            code_gen_messages_count += 1

    generated_code = ""

    for message in reversed(messages):
        msg_data = None

        if hasattr(message, 'additional_kwargs'):
            msg_data = message.additional_kwargs
        elif isinstance(message, dict):
            msg_data = message

        if msg_data and msg_data.get("type") == "code_generation":
            generated_code = msg_data.get("generated_code", "")
            break

    if not generated_code:
        error_message = CodeExecutionMessage(
            role="assistant",
            content="Code execution failed: No generated code found",
            type="code_execution",
            execution_status="error",
            model_metrics={},
            execution_logs="",
            error_details="No generated code available for execution",
            saved_model_path="",
            feature_importance={}
        )
        end_time = time.time()
        existing_messages = state.get("messages", [])
        return create_return_state(state, existing_messages + [error_message], response=None, duration=end_time - start)

    # Protokół ewaluacji jest narzucany, nie generowany: sekcje DATA_SPLITTING,
    # MODEL_TRAINING i PREDICTION są zastępowane treścią kanoniczną. Bez tego 64%
    # wygenerowanych plików raportowało liczbę obciążoną, a trzy różne protokoły
    # współistniały w jednym przebiegu (przebieg 20260828_212631, 116 plików).
    if state.get("enforce_protocol", True):
        generated_code, replaced = enforce_evaluation_protocol(
            generated_code, protocol=state.get("protocol") or PROTOCOL_CV10,
            # `or 42` zamienialo ziarno 0 na 42 - przy podziale zaleznym od ziarna przebiegu
            # przebieg z ziarnem 0 dostalby cudzy podzial
            split_seed=42 if state.get("split_seed") is None else int(state["split_seed"]),
            # strażnik zadania: te same wiersze i liczności klas co w danych wejściowych
            task_guard=task_guard_from_data(
                state.get("data_file_path") or "",
                (state.get("target_analysis") or {}).get("target_variable"))
            if state.get("task_guard", True) else None)
        missing = missing_sections(generated_code)
        if replaced:
            print(f"=== PROTOKÓŁ NARZUCONY: {', '.join(replaced)} ===")
        if missing:
            # Bez znacznikow szablon nie ma czego podmienic, a kod liczy sie wlasna walidacja.
            # Taki wynik nie jest porownywalny z reszta, a jako lider psul ocene raportowa
            # ("brak kanonicznej linii walidacji"). Badanie Haiku: 30 z ok. 420 wykonan.
            print(f"=== ODRZUCONE: brak sekcji {', '.join(missing)} — protokół niepełny ===")
            opis = (f"Kod nie zostal uruchomiony: brakuje sekcji {', '.join(missing)}. "
                    "Skrypt MUSI zachowac wszystkie znaczniki sekcji w postaci "
                    "'# === NAZWA_START ===' / '# === NAZWA_END ===' (takze DATA_SPLITTING, "
                    "MODEL_TRAINING i PREDICTION, nawet jesli sa puste) - framework wstawia w nie "
                    "staly protokol oceny. Nie pisz wlasnej walidacji ani podzialu danych.")
            msg = CodeExecutionMessage(
                role="assistant", content="Kod odrzucony: niepelny protokol",
                type="code_execution", execution_status="error", model_metrics={},
                execution_logs=opis, error_details=opis,
                saved_model_path="", feature_importance={})
            return create_return_state(state, state.get("messages", []) + [msg],
                                       response=None, duration=time.time() - start)

    existing_files = [f for f in os.listdir(SOLUTIONS_DIR) if f.startswith(f"code_{current_iteration}_")]
    revision = len(existing_files)
    save_path = os.path.join(SOLUTIONS_DIR, f"code_{current_iteration}_{revision}.py")

    try:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(generated_code)
        print(f"Saved generated code to: {save_path}")
    except Exception as e:
        print(f"Failed to save code file: {e}")

    print("=== CODE DUPLICATE CHECK ===")
    print(f"Current iteration: {current_iteration}, Revision: {revision}")

    # Odcisk KONFIGURACJI zamiast MD5 pliku: MD5 wykrywał 30% powtórzeń, odcisk 52%,
    # bo ignoruje komentarze i nazwy zmiennych, a patrzy na użyte klasy sklearn
    # oraz na znormalizowaną sekcję hiperparametrów.
    code_hash = config_fingerprint(generated_code)
    seen_hashes = state.get("seen_code_hashes", [])

    max_duplicates = state.get("max_duplicate_attempts", 3)
    duplicate_count = state.get("duplicate_count", 0)

    # Log zgodnosci (zadanie 0.1): kazda zapisana generacja z zamowiona akcja, takze duplikat,
    # bo dla epsilon duplikat to "nic sie nie zmienilo", a nie brak obserwacji.
    log_generation(state, SOLUTIONS_DIR, current_iteration, revision, generated_code,
                   duplicate=code_hash in seen_hashes,
                   leader_id=leader_id(state.get("current_best_solution")), fingerprint=code_hash)

    # Odcisk trafia do seen_hashes takze po awarii, a nie widzi FEATURE_ENGINEERING, wiec poprawna naprawa
    # debuggera bywa odrzucana bez wykonania. Tryb 'executed' liczy duplikaty tylko wobec kodu z wynikiem.
    is_duplicate = code_hash in seen_hashes
    if state.get("duplicate_check") == "executed":
        is_duplicate = code_hash in (state.get("fingerprint_metrics") or {})
    if is_duplicate:
        duplicate_count += 1
        print(f"!!! DUPLICATE CODE DETECTED (hash={code_hash[:8]}, attempt {duplicate_count}/{max_duplicates}) !!!")
        # Wynik TEJ SAMEJ konfiguracji, a nie ostatniego udanego wykonania. Wczesniej duplikat
        # dostawal metryki dowolnego poprzedniego kodu (qwen, vehicle: kopia kodu, ktory sie
        # wywalil, dostala 0,7932 innej rewizji) i kontroler uczyl sie na cudzym wyniku.
        # Konfiguracja, ktora nigdy sie nie wykonala, nie ma wyniku: pusty slownik.
        prev_metrics = dict((state.get("fingerprint_metrics") or {}).get(code_hash) or {})

        # Jedna ponowna proba w tej samej iteracji, z informacja zwrotna (--executor-fixes).
        # Przy T=0 ta sama para (lider, akcja) daje ten sam kod: stan pochlaniajacy, p=0.
        # Zmierzone w qwen38_acc2: 25 ze 100 iteracji skonczylo sie duplikatem (mfeat 13/25),
        # a ostrzezenie trafialo dopiero do nastepnej iteracji, czesto przy innej akcji.
        # Duplikat wykrywamy przed wykonaniem, wiec ponowna proba kosztuje jedno wywolanie LLM.
        if state.get("executor_fixes") and duplicate_retries_in_iteration(messages, current_iteration) < 1:
            fb = duplicate_feedback(state, code_hash, prev_metrics)
            print(f"!!! DUPLIKAT - ponowna proba z informacja zwrotna: {fb.splitlines()[1][:120]}")
            msg = CodeExecutionMessage(
                role="assistant", content="DUPLIKAT: ponowna generacja z informacja zwrotna",
                type="code_execution", execution_status="duplicate_retry",
                model_metrics={}, execution_logs=fb, error_details=fb,
                saved_model_path="", feature_importance={})
            return create_return_state(state, state.get("messages", []) + [msg],
                                       response=None, duration=time.time() - start,
                                       seen_code_hashes=seen_hashes,
                                       duplicate_count=duplicate_count)

        # If too many duplicates in a row — escalate to improvement_agent to change strategy
        dup_status = "duplicate_escalate" if duplicate_count >= max_duplicates else "duplicate"

        dup_message = CodeExecutionMessage(
            role="assistant",
            content=f"DUPLICATE CODE (attempt {duplicate_count}/{max_duplicates}) — execution skipped",
            type="code_execution",
            execution_status=dup_status,
            model_metrics=prev_metrics,
            execution_logs=f"DUPLICATE #{duplicate_count}: skipped, code identical to a previous iteration",
            error_details=f"Duplicate code detected {duplicate_count}x — improvement strategy may be exhausted.",
            saved_model_path="",
            feature_importance={}
        )
        end_time = time.time()
        existing_messages = state.get("messages", [])
        return create_return_state(state, existing_messages + [dup_message],
                                   response=None, duration=end_time - start,
                                   seen_code_hashes=seen_hashes,
                                   duplicate_count=duplicate_count)

    # --- CONTRACT STRATEGII ---------------------------------------------------
    # Czy żądana strategia faktycznie znalazła odzwierciedlenie w kodzie. Pomiar na
    # zapisanych przebiegach: class_balancing realizowało się w 22% użyć. Bez tego
    # etykieta akcji nie odpowiada akcji i kontroler uczy się z przestawionych etykiet.
    change_focus = state.get("change_focus")
    _kody = [d.get("generated_code", "") for d in
             (extract_message_data(m) or {} for m in messages)
             if d and d.get("type") == "code_generation"]
    # Punkt odniesienia kontraktu = kod, od ktorego generator WYSZEDL (najlepsze rozwiazanie),
    # nie kod poprzedniej iteracji. Zmierzone: po gorszej iteracji generator wraca do lidera,
    # kontrakt widzial "zmiane modelu" i odrzucal poprawna zmiane hiperparametrow.
    best_code = (state.get("current_best_solution") or {}).get("generated_code")
    poprzedni_kod = best_code or (_kody[-2] if len(_kody) >= 2 else "")
    max_prob_kontraktu = state.get("max_contract_attempts", 2)
    proby_kontraktu = state.get("contract_attempts", 0)

    # Kontrakt sprawdzany ZAWSZE i zapisywany - to miara zgodnosci wykonania z akcja
    # sterownika. Zmierzone: gdy wykonawca ignoruje akcje, wszystkie ramiona maja ten sam
    # rozklad nagrody i Thompson nie rozni sie od losowania (p=0,70). Wymuszenie
    # (ponowna generacja z informacja zwrotna) to osobna flaga, bo kosztuje wywolania LLM.
    # Ramie ENF (contract_detector="ast"): odrzucanie robi detektor AST ponizej; contract_ok liczony jak w kontroli
    # (regex, nie scisle), bo od niego zalezy aktualizacja sterownika - jedyna roznica ramion to odrzucanie kodu.
    _enf_ast = state.get("contract_detector") == "ast"
    contract_ok, contract_reason = (check_contract(change_focus, poprzedni_kod, generated_code,
                                                   strict=bool(state.get("enforce_contract")) and not _enf_ast)
                                    if change_focus else (None, ""))
    if contract_ok is False:
        print(f"KONTRAKT: akcja '{change_focus}' NIE odzwierciedlona w kodzie - {contract_reason[:120]}")

    if change_focus and state.get("enforce_contract", False) and _enf_ast:
        # Wymuszenie tylko na kodzie z generatora; naprawy debuggera przechodza (protokol §6.1).
        _ostatni_gen = next((d for d in (extract_message_data(m) or {} for m in reversed(messages))
                             if d and d.get("type") == "code_generation"), {})
        _z_debuggera = _ostatni_gen.get("source") == "debugger"
        _best_it = (state.get("current_best_solution") or {}).get("iteration")
        _lider = saved_code(SOLUTIONS_DIR, _best_it) if _best_it is not None else None
        ok, _d, powod = (None, None, "") if _z_debuggera else enf_check(change_focus, _lider, generated_code)
        append_jsonl(os.path.join(SOLUTIONS_DIR, ENF_LOG), {
            "iteration": current_iteration, "revision": revision, "requested": change_focus,
            "leader_iteration": _best_it, "source": "debugger" if _z_debuggera else "generator",
            "D": _d, "accepted": ok, "attempt": proby_kontraktu,
            "rejected": ok is False and proby_kontraktu < max_prob_kontraktu})
        if ok is None:
            ok = True       # brak rozstrzygniecia: bez odrzucenia
    elif change_focus and state.get("enforce_contract", False):
        ok, powod = contract_ok, contract_reason
    if change_focus and state.get("enforce_contract", False):
        if not ok and proby_kontraktu < max_prob_kontraktu:
            proby_kontraktu += 1
            sek = STRATEGY_SECTION.get(change_focus, "FEATURE_ENGINEERING")
            print(f"!!! CONTRACT NIEZREALIZOWANY ({proby_kontraktu}/{max_prob_kontraktu}): {powod}")
            fb = contract_feedback(change_focus, powod, sek,
                                    extract_section_body(generated_code, sek),
                                    state.get("seen_code_hashes", []))
            msg = CodeExecutionMessage(
                role="assistant",
                content=f"CONTRACT NIEZREALIZOWANY ({proby_kontraktu}/{max_prob_kontraktu})",
                type="code_execution", execution_status="contract_failed",
                model_metrics={}, execution_logs=powod, error_details=fb,
                saved_model_path="", feature_importance={})
            end_time = time.time()
            return create_return_state(state, state.get("messages", []) + [msg],
                                       response=None, duration=end_time - start,
                                       seen_code_hashes=seen_hashes,
                                       duplicate_count=duplicate_count,
                                       contract_attempts=proby_kontraktu,
                                       previous_generated_code=poprzedni_kod)
        if not ok:
            print(f"!!! CONTRACT NIEZREALIZOWANY po {proby_kontraktu} próbach — wykonuję; "
                  f"nagroda idzie na konto ZADANEJ akcji (ramie = 'popros o X'), niezgodnosc w dzienniku")

    seen_hashes = seen_hashes + [code_hash]

    # Dziennik prob. `seen_code_hashes` sluzy wykrywaniu duplikatow i musi zostac plaska
    # lista odciskow, wiec wyniki trzymamy osobno. Bez tego prompt mowi generatorowi,
    # CO juz zbudowano, ale nie ILE to dalo - a z historii bez wynikow nie da sie
    # wyciagnac wniosku.
    trial_log = list(state.get("trial_log") or [])
    trial_log.append({"iteration": current_iteration, "fingerprint": code_hash,
                      "status": "pending", "accuracy": None, "fold_std": None,
                      "strategy": change_focus, "contract_ok": contract_ok,
                      "leader": leader_id(state.get("current_best_solution"))})

    # --- TANIE ODSIEWANIE ZŁEGO KODU -----------------------------------------
    # 1) analiza statyczna: składnia i nieistniejące nazwy (ułamek sekundy)
    # 2) próbne uruchomienie na stratyfikowanej próbce (ok. 2 s)
    # Na zmierzonym przebiegu odsiewa 56% generacji, które i tak padłyby po
    # kilkunastu minutach treningu. Błąd trafia zwykłą ścieżką do debuggera.
    if state.get("prescreen", True):
        ok_stat, opis = check_code_statically(generated_code)
        if not ok_stat:
            print(f"ODSIEW STATYCZNY: {opis.splitlines()[-1][:120]}")
        else:
            ok_stat, opis = smoke_run(generated_code, state["data_file_path"],
                                            (state.get("target_analysis") or {}).get("target_variable"))
            if not ok_stat:
                print(f"ODSIEW PRÓBNY: {opis.splitlines()[-1][:120]}")
        if not ok_stat:
            msg = CodeExecutionMessage(
                role="assistant", content="Kod odrzucony przed uruchomieniem",
                type="code_execution", execution_status="error", model_metrics={},
                execution_logs=opis, error_details=opis,
                saved_model_path="", feature_importance={})
            end_time = time.time()
            trial_log[-1]["status"] = "rejected"
            trial_log[-1]["reason"] = opis.splitlines()[-1][:120]
            append_jsonl(os.path.join(SOLUTIONS_DIR, TRIAL_LOG), {"revision": revision, **trial_log[-1]})
            return create_return_state(state, state.get("messages", []) + [msg],
                                       response=None, duration=end_time - start,
                                       seen_code_hashes=seen_hashes,
                                       duplicate_count=duplicate_count,
                                       trial_log=trial_log)

    execution_result = execute_python_code_with_auto_install(
        generated_code, state["data_file_path"],
        budzet_sekund=state.get("execution_timeout") or DOMYSLNY_BUDZET_SEKUND)

    if execution_result["status"] == "error":
        print("\n" + "!" * 50)
        print("CRITICAL EXECUTION ERROR")
        print("!" * 50)
        print("ERROR DETAILS:")
        print(execution_result['error'])
        print("-" * 50)
        print("FULL EXECUTION LOGS:")
        print(execution_result['logs'])
        print("!" * 50 + "\n")

        analysis_prompt = f"""
        Analyze this code execution error:

        Generated Code:
        {generated_code[:1000]}...

        Error Details:
        {execution_result['error']}

        Execution Logs:
        {strip_test_lines(execution_result['logs'])}

        Provide analysis of what went wrong and suggestions for fixes.
        """

        # Analiza bledu sluzy debuggerowi. W ramieniu surogatowym debuggera nie ma —
        # niewykonalna specyfikacja jest po prostu oznaczana i las wybiera nastepna,
        # wiec to wywolanie bylo praca na marne. Zmierzone: ADASYN na cmc konczy sie
        # bledem (klasy prawie zrownowazone), co uruchamialo wywolanie do OpenAI
        # i wywracalo caly przebieg na braku kredytow.
        if state.get("analyze_errors", True):
            response = llm.invoke([HumanMessage(content=analysis_prompt)])
            error_analysis = response.content
        else:
            print("=== ANALIZA BLEDU pominieta (brak debuggera w tej sciezce) ===")
            error_analysis = execution_result.get("error", "")[:500]
    else:
        error_analysis = ""

    execution_message = CodeExecutionMessage(
        role="assistant",
        content=f"Code execution {execution_result['status']}: {execution_result.get('summary', '')}",
        type="code_execution",
        execution_status=execution_result["status"],
        model_metrics=execution_result.get("metrics", {}),
        execution_logs=strip_test_lines(execution_result["logs"]),
        error_details=execution_result.get("error", "") + "\n" + error_analysis,
        saved_model_path=execution_result.get("model_path", ""),
        feature_importance=execution_result.get("feature_importance", {})
    )

    save_iteration_metrics(state, execution_result, current_iteration)

    if execution_result.get('metrics'):
        print(f"Metrics: {execution_result['metrics']}")
    if execution_result.get('feature_importance'):
        print(f"Feature Importance: {execution_result['feature_importance']}")

    existing_messages = state.get("messages", [])
    end = time.time()
    _metrics = execution_result.get("metrics") or {}
    trial_log[-1]["status"] = "success" if execution_result["status"] == "success" else "error"
    trial_log[-1]["accuracy"] = _metrics.get("accuracy")
    trial_log[-1]["fold_std"] = _metrics.get("fold_std")
    trial_log[-1]["per_class"] = _metrics.get("per_class")
    trial_log[-1]["confusions"] = _metrics.get("confusions")

    append_jsonl(os.path.join(SOLUTIONS_DIR, TRIAL_LOG), {"revision": revision, **trial_log[-1]})
    fingerprint_metrics = dict(state.get("fingerprint_metrics") or {})
    if execution_result["status"] == "success" and _metrics:
        fingerprint_metrics[code_hash] = _metrics
    return create_return_state(state, existing_messages + [execution_message], response,
                               duration=end - start, trial_log=trial_log,
                               seen_code_hashes=seen_hashes,
                               fingerprint_metrics=fingerprint_metrics)

# Budżet czasowy na jedno wykonanie wygenerowanego kodu.
# Baseline'y (AutoGluon/FLAML) liczą się z limitem 60 s na fold, czyli ok. 10 min na zbiór.
# Wcześniejsze 6000 s dawało agentowi 100 minut na KAŻDĄ z 10 iteracji, co czyniło
# porównanie z AutoML nieuczciwym i wydłużało badanie do kilkunastu godzin.
# Przekroczenie budżetu trafia zwykłą ścieżką do debuggera, który generuje tańszy wariant.
DOMYSLNY_BUDZET_SEKUND = 900


def execute_python_code_with_auto_install(code: str, file_path: str,
                                          budzet_sekund: int = DOMYSLNY_BUDZET_SEKUND) -> dict:
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            print(f"=== EXECUTION DEBUG ===")

            data_file = os.path.join(temp_dir, "data.csv")
            import shutil
            shutil.copy2(file_path, data_file)

            data_file_python = data_file.replace("\\", "/")

            import re
            modified_code = re.sub(
                r"pd\.read_csv\s*\(\s*['\"][^'\"]*['\"]",
                f"pd.read_csv('{data_file_python}'",
                code
            )

            if "pd.read_csv(" not in modified_code and "read_csv(" not in modified_code:
                print("WARNING: No pd.read_csv found, adding data loading code")
                data_loading = f"""
import pandas as pd
import numpy as np

data = pd.read_csv('{data_file_python}')

"""
                modified_code = data_loading + modified_code
            else:
                print("Found pd.read_csv in code")

            auto_install_code = textwrap.dedent(f"""
            import subprocess
            import sys
            import traceback

            try:
                import pandas as pd
                import numpy as np
                from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder, RobustScaler
                from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
                from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
                from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
                from sklearn.linear_model import LogisticRegression
                from sklearn.svm import SVC
                from sklearn.tree import DecisionTreeClassifier
                from sklearn.neighbors import KNeighborsClassifier
            except Exception as e:
                print(f"Safety import warning: {{e}}")

            def install_package(package):
                try:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                    print(f"Successfully installed {{package}}")
                except Exception as e:
                    print(f"Failed to install {{package}}: {{e}}")

            try:
                import imblearn
            except ImportError:
                print("Installing imbalanced-learn...")
                install_package("imbalanced-learn")
                import imblearn

            try:
                import xgboost
            except ImportError:
                print("Installing xgboost...")
                install_package("xgboost")
                import xgboost

            try:
                import optuna
            except ImportError:
                print("Installing optuna...")
                install_package("optuna")
                import optuna
            """)

            full_code = auto_install_code + "\n" + modified_code

            code_file = os.path.join(temp_dir, "ml_pipeline.py")
            with open(code_file, "w", encoding="utf-8") as f:
                f.write(full_code)

            result = subprocess.run(
                [sys.executable, code_file],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=budzet_sekund
            )

            if result.returncode == 0:
                output = result.stdout
                metrics = extract_metrics_from_output(output)
                feature_importance = extract_feature_importance(temp_dir, output)
                # predykcje poza foldem zapisane przez szablon - katalog tymczasowy zaraz zniknie
                oof_path = os.path.join(temp_dir, "oof_predictions.csv")
                oof_csv = open(oof_path, encoding="utf-8").read() if os.path.exists(oof_path) else None

                print("=== EXECUTION SUCCESS DEBUG ===")

                return {
                    "status": "success",
                    "logs": output,
                    "metrics": metrics,
                    "feature_importance": feature_importance,
                    "summary": "Code executed successfully with auto-install",
                    "model_path": "",
                    "oof_csv": oof_csv,
                }
            else:
                print("!!! SUBPROCESS ERROR START !!!")
                print(result.stderr)
                print("!!! SUBPROCESS ERROR END !!!")
                return {
                    "status": "error",
                    "logs": result.stdout,
                    "error": result.stderr,
                    "summary": "Code execution failed",
                    "feature_importance": {},
                    "model_path": ""
                }

    except subprocess.TimeoutExpired:
        print("!!! TIMEOUT EXPIRED !!!")
        return {
            "status": "error",
            "logs": "",
            "error": "Code execution timed out after 10 minutes",
            "summary": "Execution timeout",
            "feature_importance": {},
            "model_path": ""
        }
    except Exception as e:
        print(f"!!! EXCEPTION CAUGHT: {e} !!!")
        print(traceback.format_exc())
        return {
            "status": "error",
            "logs": "",
            "error": f"Execution error: {str(e)}\n{traceback.format_exc()}",
            "summary": "Execution exception",
            "feature_importance": {},
            "model_path": ""
        }


def create_return_state(state: MLState, messages: list, response, duration, seen_code_hashes=None,
                        duplicate_count=None, contract_attempts=None,
                        previous_generated_code=None, trial_log=None,
                        fingerprint_metrics=None) -> MLState:
    total_tokens = 0
    if response is not None:
        total_tokens = response.usage_metadata.get('total_tokens', 0)
    if seen_code_hashes is None:
        seen_code_hashes = state.get("seen_code_hashes", [])
    if duplicate_count is None:
        duplicate_count = state.get("duplicate_count", 0)
    # Numer iteracji na komunikacie wykonania. Bez niego licznik prob debuggera
    # (route_after_debug, count_debug_retries) bral domyslnie biezaca iteracje i liczyl
    # bledy z CALEGO przebiegu: po trzecim bledzie kod naprawiony przez debugger nie byl
    # juz nigdy uruchamiany (Haiku na churn: "Retry #15").
    for m in messages:
        if isinstance(m, dict) and m.get("type") == "code_execution" and "iteration" not in m:
            m["iteration"] = state.get("iteration_count", 0)
    return {
        "data_file_path": state["data_file_path"],
        "data_summary": state["data_summary"],
        "user_objective": state["user_objective"],
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 3),
        "improvement_history": state.get("improvement_history", []),
        "messages": messages,
        "data_analysis": state.get("data_analysis", {}),
        "target_analysis": state.get("target_analysis", {}),
        "optimization_config": state.get("optimization_config"),
        "feature_engineering": state.get("feature_engineering", {}),
        "solution_history": state.get("solution_history", []),
        "current_best_solution": state.get("current_best_solution"),
        "change_focus": state.get("change_focus"),
        "execution_time": state.get("execution_time", timedelta(0)) + timedelta(seconds=duration),
        "total_tokens": state.get("total_tokens", 0) + total_tokens,
        "dataset_description": state.get("dataset_description", ""),
        "feature_importance": state.get("feature_importance", {}),
        "validation_questions": state.get("validation_questions", {}),
        "research_results": state.get("research_results", []),
        "search_validation_results": state.get("search_validation_results", {}),
        "seen_code_hashes": seen_code_hashes,
        "duplicate_count": duplicate_count,
        "max_duplicate_attempts": state.get("max_duplicate_attempts", 3),
        "contract_attempts": (contract_attempts if contract_attempts is not None
                              else state.get("contract_attempts", 0)),
        "max_contract_attempts": state.get("max_contract_attempts", 2),
        "trial_log": trial_log if trial_log is not None else state.get("trial_log", []),
        "fingerprint_metrics": (fingerprint_metrics if fingerprint_metrics is not None
                                else state.get("fingerprint_metrics", {})),
        "previous_generated_code": (previous_generated_code if previous_generated_code is not None
                                    else state.get("previous_generated_code", "")),
        "debug_count": state.get("debug_count", 0),
        "max_debug_attempts": state.get("max_debug_attempts", 3),
        "dataset_name": state.get("dataset_name", ""),
    }


def extract_feature_importance(temp_dir: str, output: str) -> dict:
    feature_importance = {}

    try:
        importance_file = os.path.join(temp_dir, "feature_importance.json")
        if os.path.exists(importance_file):
            with open(importance_file, 'r') as f:
                feature_importance = json.load(f)
            print(f"=== FEATURE IMPORTANCE LOADED FROM FILE ===")
            print(feature_importance)
        else:
            print("=== EXTRACTING FEATURE IMPORTANCE FROM LOGS ===")
            lines = output.split('\n')
            for line in lines:
                line = line.strip()
                if ':' in line and any(keyword in line.lower() for keyword in ['feature', 'importance', 'coefficient']):
                    try:
                        parts = line.split(':')
                        if len(parts) == 2:
                            feature_name = parts[0].strip()
                            importance_value = float(parts[1].strip())
                            feature_importance[feature_name] = importance_value
                    except:
                        continue

    except Exception as e:
        print(f"Error extracting feature importance: {e}")

    return feature_importance


def _normalize_metric_key(key: str) -> str | None:
    if 'accuracy' in key and 'weighted' not in key:
        return 'accuracy'
    elif 'roc' in key or 'auc' in key:
        return 'roc_auc'
    elif 'f1' in key:
        return 'f1_score'
    elif 'precision' in key:
        return 'precision'
    elif 'recall' in key:
        return 'recall'
    elif 'mse' in key:
        return 'mse'
    elif 'mae' in key:
        return 'mae'
    elif 'r2' in key or 'r-squared' in key:
        return 'r2_score'
    return None


def _parse_metric_value(value_str: str) -> float | None:
    import re
    try:
        match = re.search(r'\d+\.\d+|\d+', value_str)
        if match:
            val = float(match.group())
            if val > 1.0:
                val = val / 100.0
            if 0.0 <= val <= 1.0:
                return val
    except:
        pass
    return None


def extract_metrics_from_output(output: str) -> dict:
    import re
    metrics = {}
    folds = {}  # fold_num -> {metric: value}
    lines = output.split('\n')

    fold_pattern = re.compile(r'^fold\s+(\d+)\s+(.+)$', re.IGNORECASE)

    for line in lines:
        line = line.strip()
        if not line or ':' not in line:
            continue

        parts = line.split(':', 1)
        key = parts[0].strip()
        value_str = parts[1].strip()

        if len(key) > 60:
            continue

        key_lower = key.lower()

        # Check for per-fold metric: "Fold X MetricName: value"
        fold_match = fold_pattern.match(key_lower)
        if fold_match:
            fold_num = int(fold_match.group(1))
            metric_part = fold_match.group(2).strip()
            normalized_key = _normalize_metric_key(metric_part)
            if normalized_key:
                val = _parse_metric_value(value_str)
                if val is not None:
                    if fold_num not in folds:
                        folds[fold_num] = {}
                    folds[fold_num][normalized_key] = val
            continue

        # Mean metric line
        normalized_key = _normalize_metric_key(key_lower)
        if normalized_key:
            val = _parse_metric_value(value_str)
            if val is not None:
                metrics[normalized_key] = val

    # Diagnostyka per klasa i rozrzut foldow. Czytane osobnym torem, bo generyczny
    # parser rozbija linie po ':' i normalizuje klucz do nazwy metryki - "Class 3 Recall"
    # nadpisalby srednia wazona. Klucze PER_CLASS_JSON / CONFUSION_JSON / "Fold std"
    # nie zawieraja nazw metryk, wiec przechodza obok niego nietkniete.
    import json as _json
    for _line in lines:
        _line = _line.strip()
        try:
            if _line.startswith("PER_CLASS_JSON:"):
                metrics["per_class"] = _json.loads(_line.split(":", 1)[1].strip())
            elif _line.startswith("CONFUSION_JSON:"):
                metrics["confusions"] = _json.loads(_line.split(":", 1)[1].strip())
            elif _line.startswith("TEST_JSON:"):
                # Protokol 6:2:2: wynik na zbiorze testowym, dotknietym RAZ. Czytany osobno
                # i NIE trafia do metryki glownej - inaczej petla optymalizowalaby pod test.
                metrics["test"] = _json.loads(_line.split(":", 1)[1].strip())
            elif _line.lower().startswith("fold std:"):
                metrics["fold_std"] = float(_line.split(":", 1)[1].strip())
        except Exception:
            continue

    # Convert folds dict to sorted list
    if folds:
        max_fold = max(folds.keys())
        folds_list = []
        for i in range(1, max_fold + 1):
            folds_list.append(folds.get(i, {}))
        metrics["folds"] = folds_list

    print(f"=== PARSED METRICS: {metrics} ===")
    if folds:
        print(f"=== PARSED {len(folds)} FOLDS ===")
    return metrics


def get_solutions_dir(state: MLState) -> str:
    dataset_name = state.get("data_file_path", "unknown")
    if "/" in dataset_name or "\\" in dataset_name:
        dataset_name = os.path.basename(dataset_name).replace(".csv", "")

    base_dir = state.get("solutions_base_dir", str(AGENT_SOLUTIONS_DIR))
    solutions_dir = os.path.join(base_dir, dataset_name)
    os.makedirs(solutions_dir, exist_ok=True)
    return solutions_dir

def save_iteration_metrics(state: MLState, execution_result: dict, iteration: int):
    solutions_dir = get_solutions_dir(state)
    metrics_file = os.path.join(solutions_dir, f"metrics_iteration_{iteration}.json")

    metrics_data = {
        "iteration": iteration,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": execution_result.get("status", "unknown"),
        "metrics": execution_result.get("metrics", {}),
        "execution_logs": execution_result.get("logs", ""),
        "error_details": execution_result.get("error", "")
    }

    try:
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics_data, f, indent=2)
        print(f"Saved iteration metrics to: {metrics_file}")
        if execution_result.get("oof_csv"):
            oof_file = os.path.join(solutions_dir, f"oof_iteration_{iteration}.csv")
            with open(oof_file, "w", encoding="utf-8") as f:
                f.write(execution_result["oof_csv"])
    except Exception as e:
        print(f"Failed to save metrics: {e}")


def duplicate_retries_in_iteration(messages: list, iteration: int) -> int:
    n = 0
    for m in messages:
        d = m.additional_kwargs if hasattr(m, "additional_kwargs") else (m if isinstance(m, dict) else {})
        if (d.get("type") == "code_execution" and d.get("execution_status") == "duplicate_retry"
                and d.get("iteration", iteration) == iteration):
            n += 1
    return n


def duplicate_feedback(state: dict, code_hash: str, prev_metrics: dict) -> str:
    """Co dokladnie sie powtorzylo: lider bez zmian albo wczesniejsza proba (z wynikiem)."""
    focus = state.get("change_focus") or "initial generation"
    sekcja = STRATEGY_SECTION.get(focus, "FEATURE_ENGINEERING")
    lider = (state.get("current_best_solution") or {}).get("iteration")
    log = state.get("trial_log") or []
    lider_fp = next((t.get("fingerprint") for t in log if t.get("iteration") == lider
                     and t.get("status") == "success"), None)
    wynik = prev_metrics.get("accuracy")
    wynik_txt = f" with accuracy {wynik:.4f}" if isinstance(wynik, (int, float)) else ""
    if lider_fp == code_hash:
        co = (f"Your code is the CURRENT LEADER UNCHANGED{wynik_txt}. The action '{focus}' requires a "
              f"real change in the {sekcja} section, and you made none.")
    else:
        it = next((t.get("iteration") for t in log if t.get("fingerprint") == code_hash), None)
        gdzie = f"in iteration {it}" if it is not None else "earlier"
        co = (f"Your code repeats a configuration already evaluated {gdzie}{wynik_txt}. "
              f"Evaluating it again gives no new information.")
    return (f"DUPLICATE - NOT EXECUTED.\n{co}\n"
            f"Implement '{focus}' DIFFERENTLY: a different model, technique or component in the "
            f"{sekcja} section, or clearly different parameter values. Keep everything else valid.")
