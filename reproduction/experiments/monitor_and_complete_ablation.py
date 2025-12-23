import os
import sys
import time
import subprocess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from reproduction.experiments.ablation_study import AblationStudyRunner


base_dir = os.path.join(os.path.dirname(__file__), '../../')
generated_dir = os.path.join(base_dir, 'results/ablation_study/generated')
metrics_dir = os.path.join(base_dir, 'results/ablation_study/metrics')
variants = ['full', 'order1_only', 'no_trip_estimation']
epsilon_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

def check_if_generation_complete():
    total_expected = len(variants) * len(epsilon_values)
    generated_count = 0
    
    for variant in variants:
        for epsilon in epsilon_values:
            file_path = os.path.join(generated_dir, f'{variant}_epsilon_{epsilon:.1f}.txt')
            if os.path.exists(file_path):
                generated_count += 1
    
    return generated_count == total_expected, generated_count, total_expected

def check_if_metrics_complete():
    metrics_count = 0
    for variant in variants:
        metrics_file = os.path.join(metrics_dir, f'{variant}_metrics.json')
        if os.path.exists(metrics_file):
            metrics_count += 1
    return metrics_count == len(variants), metrics_count

def main():
    print("=" * 60)
    print("Ablation Study Monitor")
    print("=" * 60)
    print("\nMonitoring progress...")
    print("Press Ctrl+C to stop monitoring (you can resume later)\n")
    
    runner = AblationStudyRunner('taxi_traj_5000.dat', 'Taxi')
    
    last_generated_count = 0
    check_interval = 30  
    
    try:
        while True:
            gen_complete, gen_count, gen_total = check_if_generation_complete()
            
            if gen_count > last_generated_count:
                print(f"[{time.strftime('%H:%M:%S')}] Progress: {gen_count}/{gen_total} files generated ({gen_count*100//gen_total}%)")
                last_generated_count = gen_count
            
            if gen_complete:
                print("\n" + "=" * 60)
                print("✓ All trajectories generated!")
                print("=" * 60)

                print("\n2. Calculating metrics...")
                for variant in variants:
                    print(f"\n--- {runner.variants[variant]} ---")
                    runner.calculate_metrics(variant)
  
                metrics_complete, metrics_count = check_if_metrics_complete()
                
                if metrics_complete:
                    print("\n" + "=" * 60)
                    print("✓ All metrics calculated!")
                    print("=" * 60)
                    
                    print("\n3. Plotting results...")
                    runner.plot_ablation_results()
                    
                    print("\n" + "=" * 60)
                    print("✓ Ablation Study Complete!")
                    print(f"✓ Plot saved to: results/figures/taxi_ablation_study.png")
                    print("=" * 60)
                    break
                else:
                    print(f"\nWarning: Only {metrics_count}/{len(variants)} metrics calculated.")
                    break
            
            time.sleep(check_interval)
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")
        print("You can resume by running:")
        print("  python reproduction/experiments/monitor_and_complete_ablation.py")
        print("\nOr manually complete by running:")
        print("  python reproduction/experiments/ablation_study.py")
        print("  (it will skip existing files and continue)")

if __name__ == "__main__":
    main()

