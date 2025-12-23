"""
Unified reproduction script for PrivTrace experiments
Supports both Taxi and Geolife datasets
"""
import os
import sys
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from config.parameter_setter import ParSetter
from config.parameter_carrier import ParameterCarrier
from data_preparation.data_preparer import DataPreparer
from discretization.get_discretization import DisData
from primarkov.build_markov_model import ModelBuilder
from generator.state_trajectory_generation import StateGeneration
from generator.to_real_translator import RealLocationTranslator
from tools.data_writer import DataWriter
from tools.data_reader import DataReader

from reproduction.evaluation.diameter_length_jsd import evaluate_diameter_jsd, evaluate_length_jsd
from reproduction.evaluation.trajectory_density_correct import evaluate_trajectory_density_with_grid
from reproduction.evaluation.transition_pattern_correct import evaluate_transition_pattern_with_model


class ReproductionRunner:
   
    
    def __init__(self, dataset_name, dataset_display_name=None):
       
        self.dataset_name = dataset_name
        self.dataset_display_name = dataset_display_name or dataset_name.replace('.dat', '').replace('_traj', '').title()
        self.dataset_prefix = dataset_name.replace('.dat', '').replace('_traj_', '_')
        

        if 'geolife' in dataset_name.lower():
            file_prefix = 'geolife'
        elif 'taxi' in dataset_name.lower():
            file_prefix = 'taxi' 
        else:
            file_prefix = self.dataset_prefix
        
        self.base_dir = os.path.join(os.path.dirname(__file__), '../../')
        self.results_dir = os.path.join(self.base_dir, 'results')
        self.generated_dir = os.path.join(self.results_dir, f'generated_{file_prefix}')
        self.grids_dir = os.path.join(self.results_dir, f'grids_{file_prefix}')
      
        if 'taxi' in dataset_name.lower():
            self.metrics_dir = os.path.join(self.results_dir, 'metrics')
        else:
            self.metrics_dir = os.path.join(self.results_dir, f'metrics_{file_prefix}')
        
        self.figures_dir = os.path.join(self.results_dir, 'figures')
        
        if 'geolife' in dataset_name.lower():
            self.dataset_prefix = 'geolife'
        elif 'taxi' in dataset_name.lower():
            self.dataset_prefix = 'taxi'
        self.figures_dir = os.path.join(self.results_dir, 'figures')
        
        for dir_path in [self.generated_dir, self.grids_dir, self.metrics_dir, self.figures_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        self.epsilon_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
        
        self.original_file = os.path.join(self.base_dir, 'datasets', dataset_name)
    
    def generate_trajectories(self, epsilon_values=None, skip_existing=True):
        if epsilon_values is None:
            epsilon_values = self.epsilon_values
        
        epsilon_partition = np.array([0.2, 0.4, 0.4])
        writer = DataWriter()
        
        print(f"\n{'='*60}")
        print(f"Generating trajectories for {self.dataset_display_name}")
        print(f"Output directory: {self.generated_dir}")
        print(f"{'='*60}\n")
        
        epsilons_to_process = []
        for epsilon in epsilon_values:
            generated_file = os.path.join(self.generated_dir, f'{self.dataset_prefix}_epsilon_{epsilon}.txt')
            grid_file = os.path.join(self.grids_dir, f'{self.dataset_prefix}_epsilon_{epsilon}.pkl')
            if skip_existing and os.path.exists(generated_file) and os.path.exists(grid_file):
                continue
            epsilons_to_process.append(epsilon)
        
        total_count = len(epsilons_to_process)
        
        for i, epsilon in enumerate(epsilons_to_process, 1):
            generated_file = os.path.join(self.generated_dir, f'{self.dataset_prefix}_epsilon_{epsilon}.txt')
            grid_file = os.path.join(self.grids_dir, f'{self.dataset_prefix}_epsilon_{epsilon}.pkl')
            
            print(f"[{i}/{total_count}] Generating trajectories for epsilon={epsilon}...")
            start_time = datetime.now()
            
            try:
                import sys
                original_argv = sys.argv.copy()
                sys.argv = [sys.argv[0]]  
                
                par = ParSetter().set_up_args(
                    dataset_file_name=self.dataset_name,
                    epsilon=epsilon,
                    epsilon_partition=epsilon_partition
                )
                
                sys.argv = original_argv
                
                pc = ParameterCarrier(par)
                
                data_preparer = DataPreparer(par)
                trajectory_set = data_preparer.get_trajectory_set()
                
                disdata = DisData(pc)
                grid = disdata.get_discrete_data(trajectory_set)
                
                mb = ModelBuilder(pc)
                markov_model = mb.build_model(grid, trajectory_set)
                markov_model = mb.filter_model(trajectory_set, grid, markov_model)
                
                sg = StateGeneration(pc)
                state_trajectories = sg.generate_tra(markov_model)
                
                rlt = RealLocationTranslator(pc)
                real_trajectories = rlt.translate_trajectories(grid, state_trajectories)
                
                writer.save_trajectory_data_in_list_to_file(real_trajectories, generated_file)
                
                with open(grid_file, 'wb') as f:
                    pickle.dump(grid, f)
                
                elapsed = (datetime.now() - start_time).total_seconds()
                print(f"  ✓ Completed in {elapsed:.1f}s")
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"\n{'='*60}\n")
    
    def calculate_metrics(self, epsilon_values=None, skip_existing=True):
        if epsilon_values is None:
            epsilon_values = self.epsilon_values
        
        print(f"\n{'='*60}")
        print(f"Calculating metrics for {self.dataset_display_name}")
        print(f"{'='*60}\n")
        
        all_metrics = {}
        
        for i, epsilon in enumerate(epsilon_values, 1):
            generated_file = os.path.join(self.generated_dir, f'{self.dataset_prefix}_epsilon_{epsilon}.txt')
            metrics_file = os.path.join(self.metrics_dir, f'metrics_epsilon_{epsilon}.json')
            
            if skip_existing and os.path.exists(metrics_file):
                print(f"[{i}/{len(epsilon_values)}] Loading metrics for epsilon={epsilon}...")
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                    all_metrics[str(epsilon)] = metrics[str(epsilon)]
                continue
            
            if not os.path.exists(generated_file):
                print(f"[{i}/{len(epsilon_values)}] Skipping epsilon={epsilon} (no generated file)")
                continue
            
            print(f"[{i}/{len(epsilon_values)}] Calculating metrics for epsilon={epsilon}...")
            start_time = datetime.now()
            
            try:
                diameter_jsd = evaluate_diameter_jsd(self.original_file, generated_file)
                length_jsd = evaluate_length_jsd(self.original_file, generated_file)
                density_are = evaluate_trajectory_density_with_grid(
                    self.original_file, generated_file, epsilon=epsilon
                )
                transition_are = evaluate_transition_pattern_with_model(
                    self.original_file, generated_file, epsilon=epsilon
                )
                
                metrics = {
                    str(epsilon): {
                        "diameter_jsd": float(diameter_jsd),
                        "length_jsd": float(length_jsd),
                        "density_are": float(density_are),
                        "transition_are": float(transition_are)
                    }
                }
                
                with open(metrics_file, 'w') as f:
                    json.dump(metrics, f, indent=2)
                
                all_metrics[str(epsilon)] = metrics[str(epsilon)]
                
                elapsed = (datetime.now() - start_time).total_seconds()
                print(f"  ✓ Completed in {elapsed:.1f}s")
                print(f"    Diameter JSD: {diameter_jsd:.4f}")
                print(f"    Length JSD: {length_jsd:.4f}")
                print(f"    Density ARE: {density_are:.4f}")
                print(f"    Transition ARE: {transition_are:.4f}")
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
                import traceback
                traceback.print_exc()
        
        all_metrics_file = os.path.join(self.metrics_dir, 'all_metrics.json')
        with open(all_metrics_file, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        
        print(f"\n{'='*60}\n")
        return all_metrics
    
    def plot_evaluation_metrics(self, metrics=None):
        if metrics is None:
            metrics_file = os.path.join(self.metrics_dir, 'all_metrics.json')
            if not os.path.exists(metrics_file):
                print(f"Metrics file not found: {metrics_file}")
                return
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        
        epsilons = sorted([float(e) for e in metrics.keys()])
        diameter_jsd = [metrics[str(e)]['diameter_jsd'] for e in epsilons]
        length_jsd = [metrics[str(e)]['length_jsd'] for e in epsilons]
        density_are = [metrics[str(e)]['density_are'] for e in epsilons]
        transition_are = [metrics[str(e)]['transition_are'] for e in epsilons]
        
        figsize = (12, 10)
        linewidth = 2.5
        markersize = 9
        fontsize_title = 13
        fontsize_label = 11
        fontsize_axis = 10
        grid_alpha = 0.3
        colors = {
            'diameter': '#2E86AB', 
            'length': '#A23B72',  
            'density': '#F18F01',  
            'transition': '#C73E1D'  
        }
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f'{self.dataset_display_name} - PrivTrace Evaluation Metrics', 
                     fontsize=fontsize_title, fontweight='bold', y=0.995)
        
        # Diameter Distribution (JSD)
        axes[0, 0].plot(epsilons, diameter_jsd, 'o-', linewidth=linewidth, markersize=markersize, 
                        color=colors['diameter'], markerfacecolor=colors['diameter'], 
                        markeredgecolor='white', markeredgewidth=1.5)
        axes[0, 0].set_xlabel('Privacy Budget (ε)', fontsize=fontsize_label, fontweight='normal')
        axes[0, 0].set_ylabel('JSD', fontsize=fontsize_label, fontweight='normal')
        axes[0, 0].set_title('Diameter Distribution (JSD)', fontsize=fontsize_title, fontweight='bold')
        axes[0, 0].grid(True, alpha=grid_alpha, linestyle='--', linewidth=0.8)
        axes[0, 0].set_xlim([0.1, 2.1])
        axes[0, 0].tick_params(labelsize=fontsize_axis)
        
        # Length Distribution (JSD)
        axes[0, 1].plot(epsilons, length_jsd, 'o-', linewidth=linewidth, markersize=markersize,
                        color=colors['length'], markerfacecolor=colors['length'],
                        markeredgecolor='white', markeredgewidth=1.5)
        axes[0, 1].set_xlabel('Privacy Budget (ε)', fontsize=fontsize_label, fontweight='normal')
        axes[0, 1].set_ylabel('JSD', fontsize=fontsize_label, fontweight='normal')
        axes[0, 1].set_title('Length Distribution (JSD)', fontsize=fontsize_title, fontweight='bold')
        axes[0, 1].grid(True, alpha=grid_alpha, linestyle='--', linewidth=0.8)
        axes[0, 1].set_xlim([0.1, 2.1])
        axes[0, 1].tick_params(labelsize=fontsize_axis)
        
        # Trajectory Density (ARE)
        axes[1, 0].plot(epsilons, density_are, 'o-', linewidth=linewidth, markersize=markersize,
                        color=colors['density'], markerfacecolor=colors['density'],
                        markeredgecolor='white', markeredgewidth=1.5)
        axes[1, 0].set_xlabel('Privacy Budget (ε)', fontsize=fontsize_label, fontweight='normal')
        axes[1, 0].set_ylabel('ARE', fontsize=fontsize_label, fontweight='normal')
        axes[1, 0].set_title('Trajectory Density (ARE)', fontsize=fontsize_title, fontweight='bold')
        axes[1, 0].grid(True, alpha=grid_alpha, linestyle='--', linewidth=0.8)
        axes[1, 0].set_xlim([0.1, 2.1])
        axes[1, 0].tick_params(labelsize=fontsize_axis)
        
        # Transition Pattern (ARE)
        axes[1, 1].plot(epsilons, transition_are, 'o-', linewidth=linewidth, markersize=markersize,
                        color=colors['transition'], markerfacecolor=colors['transition'],
                        markeredgecolor='white', markeredgewidth=1.5)
        axes[1, 1].set_xlabel('Privacy Budget (ε)', fontsize=fontsize_label, fontweight='normal')
        axes[1, 1].set_ylabel('ARE', fontsize=fontsize_label, fontweight='normal')
        axes[1, 1].set_title('Transition Pattern (ARE)', fontsize=fontsize_title, fontweight='bold')
        axes[1, 1].grid(True, alpha=grid_alpha, linestyle='--', linewidth=0.8)
        axes[1, 1].set_xlim([0.1, 2.1])
        axes[1, 1].tick_params(labelsize=fontsize_axis)
        
        plt.tight_layout()
        
        figure_file = os.path.join(self.figures_dir, f'{self.dataset_prefix}_privtrace_evaluation.png')
        plt.savefig(figure_file, dpi=300, bbox_inches='tight')
        print(f"Saved evaluation plot: {figure_file}")
        
        plt.close()
    
    def visualize_density_comparison(self, epsilon=1.0):

        from reproduction.visualization.density_visualization import calculate_density_with_grid, plot_density_heatmap
        
        print(f"\n{'='*60}")
        print(f"Visualizing density comparison for {self.dataset_display_name} (epsilon={epsilon})")
        print(f"{'='*60}\n")
        
        grid_file = os.path.join(self.grids_dir, f'{self.dataset_prefix}_epsilon_{epsilon}.pkl')
        if not os.path.exists(grid_file):
            print(f"Grid file not found: {grid_file}")
            print("Generating grid first...")
     
            import sys
            original_argv = sys.argv.copy()
            sys.argv = [sys.argv[0]]
            
            epsilon_partition = np.array([0.2, 0.4, 0.4])
            par = ParSetter().set_up_args(
                dataset_file_name=self.dataset_name,
                epsilon=epsilon,
                epsilon_partition=epsilon_partition
            )
            
            sys.argv = original_argv
            pc = ParameterCarrier(par)
            data_preparer = DataPreparer(par)
            trajectory_set = data_preparer.get_trajectory_set()
            disdata = DisData(pc)
            grid = disdata.get_discrete_data(trajectory_set)
            with open(grid_file, 'wb') as f:
                pickle.dump(grid, f)
        else:
            with open(grid_file, 'rb') as f:
                grid = pickle.load(f)
        
        reader = DataReader()
        original_trajectories = reader.read_tra_data(self.original_file)
        
        generated_file = os.path.join(self.generated_dir, f'{self.dataset_prefix}_epsilon_{epsilon}.txt')
        if not os.path.exists(generated_file):
            print(f"Generated file not found: {generated_file}")
            return
        
        generated_trajectories = reader.read_tra_data(generated_file)
        
        print("Calculating original density...")
        original_density = calculate_density_with_grid(grid, original_trajectories, self.dataset_name, epsilon)
        
        print("Calculating generated density...")
        generated_density = calculate_density_with_grid(grid, generated_trajectories, self.dataset_name, epsilon)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'{self.dataset_display_name} - Density Visualization (ε={epsilon})', 
                     fontsize=14, fontweight='bold')
        
        plot_density_heatmap(original_density, grid, axes[0], 'Real')
        plot_density_heatmap(generated_density, grid, axes[1], 'PrivTrace')
        
        plt.tight_layout()
        
        # Save figure
        figure_file = os.path.join(self.figures_dir, f'{self.dataset_prefix}_density_comparison_epsilon_{epsilon}.png')
        plt.savefig(figure_file, dpi=300, bbox_inches='tight')
        print(f"Saved density visualization: {figure_file}")
        
        plt.close()
    
    def run_all(self, generate=True, calculate=True, plot_metrics=True, plot_density=True, density_epsilon=1.0):
        print(f"\n{'#'*60}")
        print(f"# PrivTrace Reproduction: {self.dataset_display_name}")
        print(f"{'#'*60}\n")
        
        if generate:
            self.generate_trajectories()
        
        if calculate:
            metrics = self.calculate_metrics()
        else:
            metrics = None
        
        if plot_metrics:
            self.plot_evaluation_metrics(metrics)
        
        if plot_density:
            self.visualize_density_comparison(epsilon=density_epsilon)
        
        print(f"\n{'#'*60}")
        print(f"# Reproduction Complete!")
        print(f"{'#'*60}\n")


if __name__ == "__main__":
    import sys
    
    dataset = 'geolife_traj_150.dat'
    display_name = None
    skip_generate = False
    skip_calculate = False
    skip_plot_metrics = False
    skip_plot_density = False
    density_epsilon = 1.0
    
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--dataset' and i + 1 < len(sys.argv):
            dataset = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == '--display_name' and i + 1 < len(sys.argv):
            display_name = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == '--skip_generate':
            skip_generate = True
            i += 1
        elif sys.argv[i] == '--skip_calculate':
            skip_calculate = True
            i += 1
        elif sys.argv[i] == '--skip_plot_metrics':
            skip_plot_metrics = True
            i += 1
        elif sys.argv[i] == '--skip_plot_density':
            skip_plot_density = True
            i += 1
        elif sys.argv[i] == '--density_epsilon' and i + 1 < len(sys.argv):
            density_epsilon = float(sys.argv[i + 1])
            i += 2
        else:
            i += 1
    
    runner = ReproductionRunner(dataset, display_name)
    runner.run_all(
        generate=not skip_generate,
        calculate=not skip_calculate,
        plot_metrics=not skip_plot_metrics,
        plot_density=not skip_plot_density,
        density_epsilon=density_epsilon
    )

