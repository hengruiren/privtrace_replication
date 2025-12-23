import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from reproduction.experiments.ablation_study import AblationStudyRunner

def check_complete():
    base_dir = os.path.join(os.path.dirname(__file__), '../../')
    generated_dir = os.path.join(base_dir, 'results/ablation_study/generated')
    epsilon_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    
    count = 0
    for epsilon in epsilon_values:
        file_path = os.path.join(generated_dir, f'no_trip_estimation_epsilon_{epsilon:.1f}.txt')
        if os.path.exists(file_path):
            count += 1
    
    return count == len(epsilon_values), count, len(epsilon_values)

if __name__ == "__main__":
    runner = AblationStudyRunner('taxi_traj_5000.dat', 'Taxi')
    
    print("Waiting for no_trip_estimation trajectories to complete...")
    print("Checking every 30 seconds...\n")
    
    while True:
        complete, count, total = check_complete()
        print(f"[{time.strftime('%H:%M:%S')}] Progress: {count}/{total} files generated")
        
        if complete:
            print("\n✓ All trajectories generated!")
            print("\nCalculating metrics for no_trip_estimation...")
            runner.calculate_metrics('no_trip_estimation')
            
            print("\nRegenerating ablation study plot...")
            runner.plot_ablation_results()
            
            print("\n✓ Complete! Plot updated: results/figures/taxi_ablation_study.png")
            break
        
        time.sleep(30)


