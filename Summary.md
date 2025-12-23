# Summary

### Installation / Setup
There have some version conflict and packages missing for author's original `environment.yml` file
- Install anaconda
- Use new conda enviornment: `privtrace_env.yml`
- Required packages:
    `python 3.9, numpy, networkx, torch, cvxpy, pandas, matplotlib, scipy`
---
### Files
The project contains the following directories:
- `config`
- `data_preparation`
- `discretization`
- `generator`
- `primarkov`
- `tools` 
- `datasets` folder：
  - `geolife_traj_150.dat` first 150 trajectories by geolife
  - `taxi_traj_2000/5000/10000/20000.dat` first 2000/5000/10000/20000 trajectories for taxi data
  - `taxi_traj_random_20000/200000.dat` radom 20000/200000 trajecotries for taxi data
  `python main.py --dataset_file_name=(datasets name)`
- `reproduction`
    - experiments
        `run_reproduction.py`: Main reproduction script that generates trajectories and evaluates results across multiple epsilon values
        `ablation_study.py`: Ablation study script comparing three variants: full method, order-1 Markov only, and no trip estimation
        `ablation_study_quick.py`: Quick entry script for running ablation studies
        `complete_no_trip_estimation.py`: Monitors and completes experiments for the no trip estimation variant
        `monitor_and_complete_ablation.py`: Monitors ablation study progress and automatically calculates metrics and generates plots upon completion
    - evaluation/
        `trajectory_density_correct.py`: Evaluates similarity of density distribution between generated and original trajectories
        `transition_pattern_correct.py`: Evaluates correctness of Markov transition patterns in generated trajectories
        `diameter_length_jsd.py`: Calculates statistical distribution (JSD) of trajectory diameter and length to assess generation quality
    - visualization/
        `density_visualization.py`: Generates spatial density heatmaps for original and generated trajectories
- `results`
    some results of the reproduction
---
### Data in code can modify
- `discretization/divide.py`
    divide_threshold : Maximum threshold for level-1 grid division, limiting the fineness of grid partitioning
    initial_parameter: Initial density parameter for level-1 grid division, affecting large grid partitioning
    initial_parameter (subdividing): Initial density parameter for level-2 grid subdivision, affecting small grid partitioning
---
### Experiments results
Visualize on `results/figures`
1. End to End Evaluation
   - End-to-end comparison
    geolife: `geolife_privtrace_evaluation.png`
    taxi: `taxi_privtrace_evaluation.png`
   - Density visualization
    real taxi: `taxi_10000_real_density_map.png`, `taxi_random_20000_real_density.png`, `taxi_random_20000_real_density.png`
    geolife: `geolife_density_comparison_epsilon_1.0.png`
    taxi: `taxi_density_comparison.png`
2. Ablation Study
    taxi: `taxi_ablation_study.png`
---
### Top 3 steps spend time
1. shortest path length calculate `primarkov/start_end_calibrator.py`
2. markov calculate `primarkov/mar_model.py`
3. distribution_optimization `primarkov/start_end_calibrator.py`