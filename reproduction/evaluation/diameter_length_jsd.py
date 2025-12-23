import numpy as np
from scipy.spatial.distance import jensenshannon
from tools.data_reader import DataReader


def calculate_trajectory_diameter(trajectory_array):
    if trajectory_array.shape[0] < 2:
        return 0.0
    
    points = trajectory_array
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    distances = np.sqrt(np.sum(diff ** 2, axis=2))
    
    return np.max(distances)


def calculate_trajectory_length(trajectory_array):
    if trajectory_array.shape[0] < 2:
        return 0.0
   
    diffs = np.diff(trajectory_array, axis=0)
    distances = np.sqrt(np.sum(diffs ** 2, axis=1))
    
    return np.sum(distances)


def calculate_distribution_jsd(original_file, generated_file, metric='diameter', bins=50):
    reader = DataReader()
    
    original_trajectories = reader.read_tra_data(original_file)
    generated_trajectories = reader.read_tra_data(generated_file)
    
    if metric == 'diameter':
        original_values = [calculate_trajectory_diameter(traj) for traj in original_trajectories]
        generated_values = [calculate_trajectory_diameter(traj) for traj in generated_trajectories]
    elif metric == 'length':
        original_values = [calculate_trajectory_length(traj) for traj in original_trajectories]
        generated_values = [calculate_trajectory_length(traj) for traj in generated_trajectories]
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    original_values = np.array(original_values)
    generated_values = np.array(generated_values)
    
    original_values = original_values[original_values > 0]
    generated_values = generated_values[generated_values > 0]
    
    if len(original_values) == 0 or len(generated_values) == 0:
        return 0.0

    all_values = np.concatenate([original_values, generated_values])
    min_val = np.min(all_values)
    max_val = np.max(all_values)
    
    if max_val == min_val:
        return 0.0
    
    bin_edges = np.linspace(min_val, max_val, bins + 1)

    original_hist, _ = np.histogram(original_values, bins=bin_edges, density=True)
    generated_hist, _ = np.histogram(generated_values, bins=bin_edges, density=True)
 
    original_hist = original_hist / (np.sum(original_hist) + 1e-10)
    generated_hist = generated_hist / (np.sum(generated_hist) + 1e-10)
  
    jsd = jensenshannon(original_hist, generated_hist)
    
    return jsd


def evaluate_diameter_jsd(original_file, generated_file):
    return calculate_distribution_jsd(original_file, generated_file, metric='diameter')


def evaluate_length_jsd(original_file, generated_file):
    return calculate_distribution_jsd(original_file, generated_file, metric='length')


