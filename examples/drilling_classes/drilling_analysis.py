from datetime import timedelta

import pandas as pd
from io import StringIO
from dotenv import load_dotenv

from utils.print_details import display_explanation_results, display_validation_results, \
    display_feature_engineering_results, display_target_analysis_results, display_data_analysis_results, \
    display_improvement_details, display_solution_tracking_details
from workflow import create_ml_workflow, get_analysis_results, get_validation_results, get_explanation_results, \
    get_improvement_results, get_execution_results
from utils.data_utils import create_data_summary_from_string

load_dotenv()

def main():
    print("=== DRILLING DATASET ANALYSIS WITH SOLUTION TRACKING ===")

    wine_qt = pd.read_csv('Drilling3Classes_VM3_71attr_67rec.csv')
    print("Dataset preview:")
    print(wine_qt.head())
    print(f"Dataset shape: {wine_qt.shape}")
    print()

    workflow = create_ml_workflow()
    csv_string = wine_qt.to_csv(index=False)
    data_summary = create_data_summary_from_string(csv_string)

    initial_state = {
        "data_file_path": "Drilling3Classes_VM3_71attr_67rec.csv",
        "data_summary": data_summary,
        "user_objective": "I want to classify drilling classes with accuracy of 90% with 10-fold cross validation",
        "iteration_count": 0,
        "max_iterations": 10,
        "improvement_history": [],
        "messages": [],
        "data_analysis": {},
        "target_analysis": {},
        "feature_engineering": {},
        "solution_history": [],
        "current_best_solution": None,
        "change_focus": None,
        "execution_time": timedelta(0),
        "total_tokens": 0,
        "dataset_description": """
        This is a vibro-acoustic monitoring dataset from CNC drilling machine operations.
        Contains 67 drilling cycles with 71 signal processing features extracted from accelerometer and microphone sensors.

        Sensor signals and their features:
        - TimeAccLoz1Dol: Time-domain accelerometer (bearing lower position) - min, max, mean, RMS, std
        - TimeAccLoz1Gor: Time-domain accelerometer (bearing upper position) - min, max, mean, RMS, std  
        - TimeAccOsZ: Time-domain accelerometer (Z-axis spindle) - min, max, mean, RMS, std
        - TimeAccProbka: Time-domain accelerometer (workpiece) - min, max, mean, RMS, std
        - TimeMicSignal: Time-domain microphone signal - min, max, mean, RMS, std

        FFT frequency-domain features:
        - FFTAccSignal1-4: Frequency analysis of accelerometer signals with:
          * PeakTrackFilter: Peak detection at base frequencies
          * PeakTrackFilterRange: Peak tracking in specific frequency bands (400-600 Hz, 1000-1400 Hz, 4700-5600 Hz)
          * RMSFilter: RMS values in frequency ranges

        - FFTMic: Microphone frequency analysis with RMS filters across frequency bands from 10 Hz to 12500 Hz

        All measurements captured at 25kHz sampling rate during drilling operations.

        Goal: classify drilling process quality (Class variable) based on vibro-acoustic signatures 
        to detect normal operation, tool wear, or process anomalies for predictive maintenance.
        """
    }

    print("Running ML workflow analysis with solution tracking...")
    result = workflow.invoke(initial_state, {"recursion_limit": 50})

    analysis = get_analysis_results(result)
    validation = get_validation_results(result)
    explanation = get_explanation_results(result)
    improvement = get_improvement_results(result)

    print("\n=== FINAL ANALYSIS RESULTS ===")

    display_data_analysis_results(analysis["data_analysis"])

    display_target_analysis_results(analysis["target_analysis"])

    display_feature_engineering_results(analysis["feature_engineering"])

    display_validation_results(validation)

    display_explanation_results(explanation)

    display_solution_tracking_details(analysis, result)
    display_improvement_details(improvement)
    print(f"EXECUTION TIME!: {analysis['execution_time']}")
    print(f"TOTAL TOKENS: {analysis['total_tokens']}")
    return result


if __name__ == "__main__":
    main()