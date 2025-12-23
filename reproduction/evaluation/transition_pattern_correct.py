import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from config.parameter_setter import ParSetter
from config.parameter_carrier import ParameterCarrier
from data_preparation.data_preparer import DataPreparer
from discretization.get_discretization import DisData
from primarkov.build_markov_model import ModelBuilder
from tools.general_tools import GeneralTools


def evaluate_transition_pattern_with_model(original_file, generated_file, epsilon=1.0, max_step=5):
    epsilon_partition = np.array([0.2, 0.4, 0.4])
    par = ParSetter().set_up_args(
        dataset_file_name=original_file.split('/')[-1] if '/' in original_file else original_file,
        epsilon=epsilon,
        epsilon_partition=epsilon_partition
    )
    pc = ParameterCarrier(par)

    data_preparer = DataPreparer(par)
    original_trajectory_set = data_preparer.get_trajectory_set()
    
  
    disdata = DisData(pc)
    grid = disdata.get_discrete_data(original_trajectory_set)
    
    mb = ModelBuilder(pc)
    markov_model = mb.build_model(grid, original_trajectory_set)
    
  
    markov_model.calculate_markov_probability(original_trajectory_set)
    original_transition_matrix = markov_model.real_markov_matrix
    
 
    from tools.data_reader import DataReader
    reader = DataReader()
    generated_trajectory_list = reader.read_tra_data(generated_file)

    from data_preparation.trajectory_set import TrajectorySet
    from data_preparation.trajectory import Trajectory
    
    generated_trajectory_set = TrajectorySet()
    for i, traj_array in enumerate(generated_trajectory_list):
        traj = Trajectory()
        traj.give_trajectory_list(traj_array)
        traj.give_index(i)
        generated_trajectory_set.add_trajectory(traj)

    for traj in generated_trajectory_set.trajectory_list:
        try:
            grid.level1_trajectory_point_to_cell(traj, illegal_index_process_method='error')
        except ValueError:
            
            point_array = traj.get_trajectory_list()
            x_bins = grid.get_x_divide_bins()
            y_bins = grid.get_y_divide_bins()
            
            point_array[:, 0] = np.clip(point_array[:, 0], x_bins[0], x_bins[-1])
            point_array[:, 1] = np.clip(point_array[:, 1], y_bins[0], y_bins[-1])
            traj.give_trajectory_list(point_array)
            grid.level1_trajectory_point_to_cell(traj, illegal_index_process_method='error')
    
    grid.calculate_index_array_for_set(generated_trajectory_set)

    grid.usable_array_of_set(generated_trajectory_set)
    generated_trajectory_set.get_simple_trajectory(grid.usable_subcell_index_to_real_index_dict)
    
    mb_gen = ModelBuilder(pc)
    markov_model_gen = mb_gen.build_model(grid, generated_trajectory_set)
    
    markov_model_gen.calculate_markov_probability(generated_trajectory_set)
    generated_transition_matrix = markov_model_gen.real_markov_matrix
    
    gt = GeneralTools()
    
    if np.sum(original_transition_matrix) == 0 or np.sum(generated_transition_matrix) == 0:
        return 0.0
    
    are = gt.matrix_relative_error_with_order_1(
        original_transition_matrix, 
        generated_transition_matrix
    )
    
    return are

