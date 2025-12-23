import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from data_preparation.trajectory_set import TrajectorySet
from data_preparation.trajectory import Trajectory


def calculate_density_with_grid(grid, trajectory_list, dataset_name=None, epsilon=1.0):
    trajectory_set = TrajectorySet()
    for i, traj_array in enumerate(trajectory_list):
        traj = Trajectory()
        traj.give_trajectory_list(traj_array)
        traj.give_index(i)
        traj.give_point_number(traj_array.shape[0])
        trajectory_set.add_trajectory(traj)
    
    for traj in trajectory_set.trajectory_list:
        try:
            grid.level1_trajectory_point_to_cell(traj, illegal_index_process_method='error')
        except ValueError:
            # points are outside boundaries, clip them
            point_array = traj.get_trajectory_list()
            x_bins = grid.get_x_divide_bins()
            y_bins = grid.get_y_divide_bins()
            point_array[:, 0] = np.clip(point_array[:, 0], x_bins[0], x_bins[-1])
            point_array[:, 1] = np.clip(point_array[:, 1], y_bins[0], y_bins[-1])
            traj.give_trajectory_list(point_array)
            grid.level1_trajectory_point_to_cell(traj, illegal_index_process_method='error')
    
    grid.level1_density(trajectory_set)
    density = grid.get_level1_real_density()
    
    return density


def plot_density_heatmap(density, grid, ax, title):
    cell_number = grid.get_level1_cell_number()
    cell_positions = grid.level1_cell_position
    
    max_row = int(np.max(cell_positions[:, 0])) + 1
    max_col = int(np.max(cell_positions[:, 1])) + 1
    
    density_matrix = np.zeros((max_row, max_col))
    
    for i in range(cell_number):
        if i < len(density):
            row = int(cell_positions[i, 0])
            col = int(cell_positions[i, 1])
            density_matrix[row, col] = density[i]
    
    density_matrix = np.sqrt(density_matrix)
    
    extent = [0, max_col, 0, max_row]
    
    cmap = 'Purples' 
    fontsize_title = 12
    fontsize_label = 10
    
    vmin = 0
    vmax = np.max(density_matrix) if np.max(density_matrix) > 0 else 1
    

    im = ax.imshow(density_matrix, 
                   extent=extent,
                   origin='lower',
                   aspect='auto',
                   cmap=cmap,
                   interpolation='nearest',
                   vmin=vmin,
                   vmax=vmax)
    

    ax.set_facecolor('white')
    ax.spines['bottom'].set_color('black')
    ax.spines['top'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['right'].set_color('black')
    
    ax.set_title(title, fontsize=fontsize_title, fontweight='bold', pad=10)
    ax.set_xlabel('Grid Column', fontsize=fontsize_label, fontweight='normal')
    ax.set_ylabel('Grid Row', fontsize=fontsize_label, fontweight='normal')
    ax.tick_params(labelsize=fontsize_label, colors='black')
    

    cbar = plt.colorbar(im, ax=ax, label='√Density', pad=0.02)
    cbar.set_label('√Density', fontsize=fontsize_label, fontweight='normal')
    cbar.ax.tick_params(labelsize=fontsize_label)

