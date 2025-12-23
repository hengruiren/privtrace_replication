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
from primarkov.mar_model import MarkovModel
from generator.state_trajectory_generation import StateGeneration
from generator.to_real_translator import RealLocationTranslator
from generator.trajectory_generator import Generator
from tools.data_writer import DataWriter
from tools.data_reader import DataReader

from reproduction.evaluation.diameter_length_jsd import evaluate_diameter_jsd, evaluate_length_jsd
from reproduction.evaluation.trajectory_density_correct import evaluate_trajectory_density_with_grid
from reproduction.evaluation.transition_pattern_correct import evaluate_transition_pattern_with_model


class AblationStudyRunner:
    
    def __init__(self, dataset_name, dataset_display_name=None):
        self.dataset_name = dataset_name
        self.dataset_display_name = dataset_display_name or dataset_name.replace('.dat', '').replace('_traj', '').title()
        
        self.base_dir = os.path.join(os.path.dirname(__file__), '../../')
        self.results_dir = os.path.join(self.base_dir, 'results')
        self.ablation_dir = os.path.join(self.results_dir, 'ablation_study')
        self.generated_dir = os.path.join(self.ablation_dir, 'generated')
        self.grids_dir = os.path.join(self.ablation_dir, 'grids')
        self.metrics_dir = os.path.join(self.ablation_dir, 'metrics')
        self.figures_dir = os.path.join(self.results_dir, 'figures')
        
        for dir_path in [self.generated_dir, self.grids_dir, self.metrics_dir, self.figures_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        self.epsilon_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
        
        self.original_file = os.path.join(self.base_dir, 'datasets', dataset_name)
        
        self.variants = {
            'full': 'Full PrivTrace',
            'order1_only': 'Order-1 Only',
            'no_trip_estimation': 'No Trip Estimation'
        }
    
    def generate_variant_trajectories(self, variant_name, epsilon_values=None, skip_existing=True):
        if epsilon_values is None:
            epsilon_values = self.epsilon_values
        
        epsilon_partition = np.array([0.2, 0.4, 0.4])
        writer = DataWriter()
        
        for i, epsilon in enumerate(epsilon_values):
            print(f"[{i+1}/{len(epsilon_values)}] Generating {variant_name} trajectories for epsilon={epsilon}...")
            
            output_file = os.path.join(self.generated_dir, f'{variant_name}_epsilon_{epsilon:.1f}.txt')
            grid_file = os.path.join(self.grids_dir, f'{variant_name}_epsilon_{epsilon:.1f}_grid.pkl')
            
            if skip_existing and os.path.exists(output_file):
                print(f"  Skipping epsilon={epsilon} (file exists)")
                continue
            
            try:
                par = ParSetter().set_up_args(
                    dataset_file_name=self.dataset_name,

                    epsilon=epsilon,
                    epsilon_partition=epsilon_partition
                )
                pc = ParameterCarrier(par)
                
                # Prepare data
                data_preparer = DataPreparer(par)
                trajectory_set = data_preparer.get_trajectory_set()
                
                # Create grid
                disdata = DisData(pc)
                grid = disdata.get_discrete_data(trajectory_set)
                
                # Build and filter model based on variant
                mb = ModelBuilder(pc)
                markov_model = mb.build_model(grid, trajectory_set)
                
                if variant_name == 'no_trip_estimation':
                    markov_model.start_end_trip_distribution_calibration()
                    
                
                    all_usable_state_number = grid.usable_state_number
                    start_freq = markov_model.noisy_markov_matrix[-2, :all_usable_state_number]
                    end_freq = markov_model.noisy_markov_matrix[:all_usable_state_number, -1]
                    
                    
                    for i in range(all_usable_state_number):
                        for j in range(all_usable_state_number):
                            if start_freq[i] > 0 and end_freq[j] > 0:
                                if markov_model.shortest_lengths[i, j] > 0:
                                    markov_model.optimized_start_end_distribution[i, j] = \
                                        start_freq[i] * end_freq[j] / markov_model.shortest_lengths[i, j]
                                else:
                                    rough_len = markov_model.level1_length_of_two_usable_state(i, j)
                                    if rough_len > 0:
                                        markov_model.optimized_start_end_distribution[i, j] = \
                                            start_freq[i] * end_freq[j] / rough_len
                    
                    row_sums = np.sum(markov_model.optimized_start_end_distribution, axis=1)
                    for i in range(all_usable_state_number):
                        if row_sums[i] > 0:
                            markov_model.optimized_start_end_distribution[i, :] /= row_sums[i]
                        else:
                            markov_model.optimized_start_end_distribution[i, :] = 1.0 / all_usable_state_number
                    
                    markov_model.give_level1_length_thresholds()
                    
             
                    markov_model.get_sensitive_state()
                    markov_model.set_up_guideposts(grid)
                    markov_model.give_guidepost_order2_info(trajectory_set)
                    markov_model.add_noise_to_guidepost()
                    markov_model.order1_and_2_end_consistency()
                else:
                    markov_model = mb.filter_model(trajectory_set, grid, markov_model)
                
         
                if variant_name == 'order1_only':
                    markov_model.guidepost_indicator = np.zeros(markov_model.all_state_number, dtype=bool)
                    markov_model.guidepost_set = []
                    markov_model.index_dict = np.zeros(markov_model.all_state_number, dtype=int) - 1
                
                with open(grid_file, 'wb') as f:
                    pickle.dump(grid, f)
                
                sg = StateGeneration(pc)
                
                st_tra_list = sg.generate_tra(markov_model)
                

                rlt = RealLocationTranslator(pc)
                real_tra_list = rlt.translate_trajectories(grid, st_tra_list)
                
    
                writer.save_trajectory_data_in_list_to_file(real_tra_list, output_file)
                print(f"  Saved: {output_file}")
                
            except Exception as e:
                print(f"  Error generating epsilon={epsilon}: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"Completed generation for variant: {variant_name}")
    
    def calculate_metrics(self, variant_name, epsilon_values=None):
        if epsilon_values is None:
            epsilon_values = self.epsilon_values
        
        metrics = {}
        
        for epsilon in epsilon_values:
            generated_file = os.path.join(self.generated_dir, f'{variant_name}_epsilon_{epsilon:.1f}.txt')
            
            if not os.path.exists(generated_file):
                print(f"Warning: Generated file not found for {variant_name} epsilon={epsilon}")
                continue
            
            print(f"Calculating metrics for {variant_name} epsilon={epsilon}...")
            
            try:
                # Calculate all metrics
                diameter_jsd = evaluate_diameter_jsd(self.original_file, generated_file)
                length_jsd = evaluate_length_jsd(self.original_file, generated_file)
                
                # Load grid for density and transition pattern evaluation
                grid_file = os.path.join(self.grids_dir, f'{variant_name}_epsilon_{epsilon:.1f}_grid.pkl')
                if os.path.exists(grid_file):
                    with open(grid_file, 'rb') as f:
                        grid = pickle.load(f)
                    
                    density_are = evaluate_trajectory_density_with_grid(
                        self.original_file, generated_file, epsilon=epsilon)
                    transition_are = evaluate_transition_pattern_with_model(
                        self.original_file, generated_file, epsilon=epsilon)
                else:
                    print(f"  Warning: Grid file not found, using default evaluation")
                    density_are = evaluate_trajectory_density_with_grid(
                        self.original_file, generated_file, epsilon=epsilon)
                    transition_are = evaluate_transition_pattern_with_model(
                        self.original_file, generated_file, epsilon=epsilon)
                
                metrics[str(epsilon)] = {
                    'diameter_jsd': float(diameter_jsd),
                    'length_jsd': float(length_jsd),
                    'density_are': float(density_are),
                    'transition_are': float(transition_are)
                }
                
                print(f"  Diameter JSD: {diameter_jsd:.4f}")
                print(f"  Length JSD: {length_jsd:.4f}")
                print(f"  Density ARE: {density_are:.4f}")
                print(f"  Transition ARE: {transition_are:.4f}")
                
            except Exception as e:
                print(f"  Error calculating metrics for epsilon={epsilon}: {e}")
                import traceback
                traceback.print_exc()
        
        metrics_file = os.path.join(self.metrics_dir, f'{variant_name}_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics: {metrics_file}")
        
        return metrics
    
    def plot_ablation_results(self):
        """Plot ablation study results"""
        all_metrics = {}
        for variant_name in self.variants.keys():
            metrics_file = os.path.join(self.metrics_dir, f'{variant_name}_metrics.json')
            if os.path.exists(metrics_file):
                with open(metrics_file, 'r') as f:
                    all_metrics[variant_name] = json.load(f)
            else:
                print(f"Warning: Metrics file not found for {variant_name}")
        
        if len(all_metrics) == 0:
            print("No metrics found. Please run calculate_metrics first.")
            return
        
        common_epsilons = set()
        for variant_metrics in all_metrics.values():
            if variant_metrics and len(variant_metrics) > 0: 
                common_epsilons.update(variant_metrics.keys())
        common_epsilons = sorted([float(e) for e in common_epsilons])
        
        if len(common_epsilons) == 0:
            print("No valid metrics found. Please run calculate_metrics first.")
            return
        
        metrics_to_plot = {
            'diameter_jsd': 'Diameter Distribution (JSD)',
            'length_jsd': 'Length Distribution (JSD)',
            'density_are': 'Trajectory Density (ARE)',
            'transition_are': 'Transition Pattern (ARE)'
        }
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(f'{self.dataset_display_name} - Ablation Study', 
                     fontsize=14, fontweight='bold', y=0.995)
        
        for col_idx, (metric_key, metric_name) in enumerate(metrics_to_plot.items()):
            ax_top = axes[0, col_idx]
            
            if 'full' in all_metrics and 'order1_only' in all_metrics:
                full_values = [all_metrics['full'].get(str(e), {}).get(metric_key, np.nan) for e in common_epsilons]
                order1_values = [all_metrics['order1_only'].get(str(e), {}).get(metric_key, np.nan) for e in common_epsilons]
                
        
                valid_indices = [i for i in range(len(common_epsilons)) 
                               if not (np.isnan(full_values[i]) or np.isnan(order1_values[i]))]
                eps_valid = [common_epsilons[i] for i in valid_indices]
                full_valid = [full_values[i] for i in valid_indices]
                order1_valid = [order1_values[i] for i in valid_indices]
                
                ax_top.plot(eps_valid, order1_valid, 'o-', linewidth=2.5, markersize=8,
                           color='#C73E1D', markerfacecolor='#C73E1D', 
                           markeredgecolor='white', markeredgewidth=1.5, label='Order-1 Only')
                ax_top.plot(eps_valid, full_valid, '^-', linewidth=2.5, markersize=8,
                           color='#2E86AB', markerfacecolor='#2E86AB',
                           markeredgecolor='white', markeredgewidth=1.5, label='Full PrivTrace')
                ax_top.legend(loc='best', fontsize=9)
            
            ax_top.set_xlabel('Privacy Budget (ε)', fontsize=10, fontweight='normal')
            ax_top.set_ylabel('JSD' if 'jsd' in metric_key else 'ARE', fontsize=10, fontweight='normal')
            ax_top.set_title(metric_name, fontsize=11, fontweight='bold')
            ax_top.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
            ax_top.set_xlim([0.1, 2.1])
            ax_top.tick_params(labelsize=9)
            
            
            ax_bottom = axes[1, col_idx]
            
            if 'full' in all_metrics and 'no_trip_estimation' in all_metrics:
                no_trip_metrics = all_metrics['no_trip_estimation']
                if no_trip_metrics and len(no_trip_metrics) > 0:
                    full_values = [all_metrics['full'].get(str(e), {}).get(metric_key, np.nan) for e in common_epsilons]
                    no_trip_values = [no_trip_metrics.get(str(e), {}).get(metric_key, np.nan) for e in common_epsilons]
       
                    valid_indices = [i for i in range(len(common_epsilons)) 
                                   if not (np.isnan(full_values[i]) or np.isnan(no_trip_values[i]))]
                    if len(valid_indices) > 0:
                        eps_valid = [common_epsilons[i] for i in valid_indices]
                        full_valid = [full_values[i] for i in valid_indices]
                        no_trip_valid = [no_trip_values[i] for i in valid_indices]
                        
                        ax_bottom.plot(eps_valid, no_trip_valid, 'o-', linewidth=2.5, markersize=8,
                                      color='#C73E1D', markerfacecolor='#C73E1D',
                                      markeredgecolor='white', markeredgewidth=1.5, label='No Trip Estimation')
                        ax_bottom.plot(eps_valid, full_valid, '^-', linewidth=2.5, markersize=8,
                                      color='#2E86AB', markerfacecolor='#2E86AB',
                                      markeredgecolor='white', markeredgewidth=1.5, label='Full PrivTrace')
                        ax_bottom.legend(loc='best', fontsize=9)
                else:
                    ax_bottom.text(0.5, 0.5, 'No Trip Estimation\ndata not available', 
                                  ha='center', va='center', transform=ax_bottom.transAxes,
                                  fontsize=12, color='gray')
            
            ax_bottom.set_xlabel('Privacy Budget (ε)', fontsize=10, fontweight='normal')
            ax_bottom.set_ylabel('JSD' if 'jsd' in metric_key else 'ARE', fontsize=10, fontweight='normal')
            ax_bottom.set_title(metric_name, fontsize=11, fontweight='bold')
            ax_bottom.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
            ax_bottom.set_xlim([0.1, 2.1])
            ax_bottom.tick_params(labelsize=9)
        
        plt.tight_layout()
        
        figure_file = os.path.join(self.figures_dir, f'{self.dataset_display_name.lower()}_ablation_study.png')
        plt.savefig(figure_file, dpi=300, bbox_inches='tight')
        print(f"Saved ablation study plot: {figure_file}")
        
        plt.close()
    
    def run_full_study(self):
        print("=" * 60)
        print("Starting Ablation Study")
        print("=" * 60)
        
        print("\n1. Generating trajectories...")
        for variant_name in self.variants.keys():
            print(f"\n--- {self.variants[variant_name]} ---")
            self.generate_variant_trajectories(variant_name)

        print("\n2. Calculating metrics...")
        for variant_name in self.variants.keys():
            print(f"\n--- {self.variants[variant_name]} ---")
            self.calculate_metrics(variant_name)
        
        print("\n3. Plotting results...")
        self.plot_ablation_results()
        
        print("\n" + "=" * 60)
        print("Ablation Study Complete!")
        print("=" * 60)


if __name__ == "__main__":
    runner = AblationStudyRunner('taxi_traj_5000.dat', 'Taxi')
    runner.run_full_study()

