from sklearn.datasets import make_circles, make_moons
import pandas as pd
import os
import yaml
import shutil

BASE_PATH = "/mnt/e/MLAgents"

samples = [100, 200, 300, 400, 500, 600, 700]

source_run_py = '/mnt/e/MLAgents/benchmark_examples/breast_cancer/run.py'

for n in samples:
    X_circles, y_circles = make_circles(n_samples=n, noise=0.1, random_state=42)
    df_circles = pd.DataFrame(X_circles, columns=['x', 'y'])
    df_circles['label'] = y_circles

    folder_circles = f'{BASE_PATH}/benchmark_examples/circles_{n}'
    os.makedirs(folder_circles, exist_ok=True)
    csv_path_circles = f'circles_{n}.csv'
    df_circles.to_csv(f'{folder_circles}/{csv_path_circles}', index=False)

    config_circles = {
        'dataset_name': f'circles_{n}',
        'dataset_path': csv_path_circles,
        'objective': f'I want to build a classification model that achieves at least 90% accuracy on this circular dataset with {n} samples. The data consists of two concentric circles with Gaussian noise, making it challenging for linear classifiers.',
        'max_iterations': 15,
        'reference_metrics': {
            'accuracy': 0.89
        },
        'dataset_description': ''
    }

    with open(f'{folder_circles}/config.yaml', 'w') as f:
        yaml.dump(config_circles, f, default_flow_style=False, sort_keys=False)

    shutil.copy(source_run_py, f'{folder_circles}/run.py')

    X_moons, y_moons = make_moons(n_samples=n, noise=0.1, random_state=42)
    df_moons = pd.DataFrame(X_moons, columns=['x', 'y'])
    df_moons['label'] = y_moons

    folder_moons = f'{BASE_PATH}/benchmark_examples/moons_{n}'
    os.makedirs(folder_moons, exist_ok=True)
    csv_path_moons = f'moons_{n}.csv'
    df_moons.to_csv(f'{folder_moons}/{csv_path_moons}', index=False)

    config_moons = {
        'dataset_name': f'moons_{n}',
        'dataset_path': csv_path_moons,
        'objective': f'I want to build a classification model that achieves at least 90% accuracy on this moons dataset with {n} samples. The data consists of two interleaving half-circles with Gaussian noise, creating a non-linear decision boundary.',
        'max_iterations': 15,
        'reference_metrics': {
            'accuracy': 0.89
        },
        'dataset_description': ''
    }

    with open(f'{folder_moons}/config.yaml', 'w') as f:
        yaml.dump(config_moons, f, default_flow_style=False, sort_keys=False)

    shutil.copy(source_run_py, f'{folder_moons}/run.py')