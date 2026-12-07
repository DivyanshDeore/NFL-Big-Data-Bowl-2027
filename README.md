# NFL Big Data Bowl 2027 - Combine to NFL Performance Analytics

## Project Overview

This project presents two sports analytics research solutions developed for the NFL Big Data Bowl 2027 competition hosted on Kaggle.

The primary objective is to uncover meaningful relationships between NFL Scouting Combine sensor tracking data and future regular-season NFL player performance.

The project combines data science, machine learning, mathematical modeling, statistical analysis, and sports performance analytics to investigate movement characteristics that traditional scouting measurements may overlook.

## Competition Details

- **Competition:** NFL Big Data Bowl 2027
- **Platform:** Kaggle
- **Domain:** Sports Analytics, Data Science and Machine Learning
- **Programming Language:** Python
- **Competition Theme:** Combine to NFL Performance
- **Sensor Tracking Frequency:** 10 Hz
- **Total Prize Pool:** $100,000
- **Submission Format:** Kaggle Writeup with Public Notebook

[Official Competition Link](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027)

## Problem Statement

Traditional NFL scouting relies on standardized physical performance measurements, including:

- 40-yard dash
- Short shuttle
- Three-cone drill
- Vertical jump
- Physical measurements

Although these measurements provide valuable information about athletic performance, they do not fully describe how players accelerate, decelerate, change direction, and recover during movement.

The competition challenges participants to analyze detailed sensor tracking data collected during the NFL Scouting Combine and investigate how these movement characteristics relate to actual regular-season NFL performance.

The objective is to develop practical and statistically supported insights that could assist coaches, scouts, and football analysts.

## Proposed Solutions

This repository contains two independent analytical research projects.

| Project | Beyond Top Speed | Turn & Recover |
|---|---|---|
| Position group | Wide receivers | Offensive linemen |
| Combine drill | 40-yard dash | 5-10-5 short shuttle |
| Proposed metric | Acceleration variability | Two-yard recovery time |
| NFL outcome | Receiver separation | Pressure allowed percentage |
| Machine learning | Ridge Regression | Ridge Regression |
| Validation | Draft-class holdout | Draft-class holdout |
| Application | Receiver scouting | Pass protection analysis |

---

# Solution 1 - Beyond Top Speed

## Research Title

Beyond Top Speed: Does Acceleration Consistency Translate to Rookie Receiver Separation?

## Research Objective

The first solution investigates whether acceleration variability during the NFL Combine 40-yard dash provides additional predictive information about rookie wide receiver separation beyond traditional sprint completion time.

Two players may complete a sprint in approximately the same time while demonstrating different acceleration patterns.

The proposed research investigates whether these differences contain useful information about future on-field performance.

## Solution Methodology

### 1. Player Selection

The analysis focuses specifically on wide receivers.

Players are identified using their unique NFL identification numbers and recorded roster positions.

### 2. Sensor Tracking Analysis

The project uses official NFL Combine tracking data recorded at approximately 10 observations per second.

The tracking measurements provide information about:

- Player position
- Movement speed
- Acceleration
- Distance traveled
- Changes in movement characteristics

### 3. Data Preprocessing

The preprocessing stage includes:

- Selecting relevant 40-yard dash attempts.
- Removing non-player tracking entities.
- Handling invalid and missing measurements.
- Checking sensor sampling intervals.
- Filtering incomplete or unsuitable movement trajectories.
- Matching Combine records with NFL player information.

### 4. Acceleration Feature Engineering

The speed measurements are smoothed using a Savitzky-Golay filter to reduce short-term measurement noise.

Signed acceleration is then estimated from changes in speed over time.

The calculation focuses on the middle 20% to 80% of the recorded sprint distance.

This reduces sensitivity to uncertain starting and stopping points.

### 5. Median Absolute Deviation

The proposed movement metric uses Median Absolute Deviation, also known as MAD.

MAD measures the variability of acceleration around its median value.

Formula:

    MAD = Median(|Acceleration - Median Acceleration|)

A smaller MAD indicates less variable acceleration within the selected movement window.

However, lower acceleration variability does not automatically indicate superior athletic performance. Its predictive usefulness must be established through statistical validation.

When multiple qualifying sprint attempts are available, the notebook uses the median feature value across those attempts.

### 6. Linking Combine and NFL Performance

Combine sensor features are matched with regular-season NFL performance records using unique NFL player IDs.

The analysis includes:

- Regular-season games only.
- Games occurring during each player's draft year.
- Recorded receiver routes.
- Valid receiver separation measurements.
- A minimum of 20 qualifying plays per player.

The target variable is the player's average separation at the time of the forward pass.

### 7. Machine Learning Models

Two Ridge Regression models are compared.

#### Baseline Model

Input feature:

- Official 40-yard dash completion time.

#### Enhanced Model

Input features:

- Official 40-yard dash completion time.
- Sensor-derived acceleration variability.

Both models use fixed Ridge regularization with alpha equal to 1.

The objective is to determine whether adding sensor-derived movement information reduces prediction error.

### 8. Model Validation

The primary evaluation uses:

- Training data: 2023 and 2024 draft classes.
- Testing data: 2025 draft class.

The held-out draft class provides an evaluation on players not used during model training.

Additional leave-one-draft-class-out evaluations and a common-route sensitivity analysis are performed to examine the robustness of the findings.

### 9. Performance Evaluation

The models are evaluated using Mean Absolute Error, also known as MAE.

Formula:

    MAE = Sum of absolute prediction errors / Number of players

The error is measured in yards of receiver separation.

A lower MAE indicates better predictive performance.

Improvement is calculated as:

    Improvement = Baseline MAE - Enhanced MAE

A positive improvement indicates that the enhanced model achieved a lower prediction error on the evaluated sample.

Paired bootstrap confidence intervals are used to estimate uncertainty in the observed improvement.

## Potential Practical Applications

If supported by the experimental results, this solution could help:

- Identify movement characteristics overlooked by traditional sprint timings.
- Supplement wide receiver scouting assessments.
- Analyze acceleration patterns during athletic development.
- Identify players requiring additional movement analysis.
- Support position-specific coaching and training evaluations.

---

# Solution 2 - Turn & Recover

## Research Title

Turn & Recover: From Combine Agility to NFL Pass Protection

## Research Objective

The second solution investigates whether the time required by an offensive lineman to regain two yards after changing direction during the NFL Combine short shuttle provides additional predictive information about rookie-season pass protection.

Traditional shuttle timing measures the total duration of an agility drill but does not separately describe recovery after each direction change.

This project proposes a sensor-derived recovery metric to examine that movement characteristic.

## Understanding the Short Shuttle

The 5-10-5 short shuttle consists of three movement stages:

1. Move five yards in one direction.
2. Reverse direction and move ten yards.
3. Reverse direction again and move five yards.

The drill evaluates acceleration, deceleration, agility, and direction-changing ability.

## Solution Methodology

### 1. Offensive Line Player Selection

The analysis focuses on offensive-line prospects participating in the NFL Scouting Combine.

Players are categorized into roster-position groups, including:

- Offensive tackles
- Interior and other offensive linemen

### 2. Movement Trajectory Processing

The project analyzes the X and Y coordinates recorded by Combine tracking sensors.

The tracking data is processed to identify valid short-shuttle trajectories.

Incomplete trajectories, unsuitable sampling intervals, and nonstandard movement patterns are excluded.

### 3. Principal Component Analysis

A principal-axis projection based on Principal Component Analysis concepts is used to identify the dominant direction of movement.

This transforms two-dimensional tracking coordinates into a one-dimensional representation along the main shuttle axis.

The approach simplifies the identification of direction changes and movement distances.

A centered three-frame median filter is used to smooth the projected trajectory.

### 4. Direction Change Detection

The algorithm identifies the two principal turning points in the shuttle trajectory.

It examines:

- The first direction reversal.
- The second direction reversal.
- Movement after each turn.
- Time required to travel two yards in the new direction.

The notebook checks whether the trajectory approximately follows the expected shuttle structure.

### 5. Two-Yard Recovery Metric

The proposed feature measures the average time required to cover two yards after each direction reversal.

Formula:

    Recovery Time = (First Turn Recovery + Second Turn Recovery) / 2

Example:

- First turn recovery: 0.6 seconds
- Second turn recovery: 0.8 seconds

Therefore:

    Recovery Time = (0.6 + 0.8) / 2
                  = 0.7 seconds

A smaller recovery time indicates that the player covered the specified distance more quickly after changing direction.

Linear interpolation between tracking frames estimates the time at which the player crosses the two-yard recovery threshold.

The metric is a proposed movement indicator, not a direct measurement of reaction time, muscular force, or blocking ability.

### 6. NFL Performance Analysis

The Combine measurements are linked with regular-season rookie offensive-line performance.

The target variable is the pressure allowed percentage.

Formula:

    Pressure Allowed Percentage =
    (Plays Allowing Pressure / Eligible Recorded Plays) x 100

The primary analysis requires at least 40 eligible plays with valid pressure labels per player.

Missing pressure measurements are not treated as successful blocks.

A secondary sensitivity analysis increases the minimum requirement to 80 eligible plays.

### 7. Machine Learning Models

Two Ridge Regression models are developed.

#### Baseline Model

Input features:

- Official short-shuttle completion time.
- Combine body weight.
- Roster-position group.

#### Enhanced Model

Input features:

- Official short-shuttle completion time.
- Combine body weight.
- Roster-position group.
- Sensor-derived two-yard recovery time.

Both models use fixed Ridge regularization with alpha equal to 5.

Numerical feature scaling and categorical encoding are fitted using training data only.

Roster position is used as a retrospective descriptive feature and is not assumed to be available in exactly the same form before the draft.

### 8. Statistical Validation

The primary evaluation uses:

- Training data: 2023 and 2024 draft classes.
- Testing data: 2025 draft class.

Additional evaluation techniques include:

- Leave-one-draft-class-out validation.
- Player-level paired bootstrap confidence intervals.
- Minimum-play-count sensitivity analysis.
- Cohort eligibility analysis.
- Comparison of baseline and enhanced prediction errors.

### 9. Model Evaluation

Mean Absolute Error is used to compare predicted and observed pressure allowed percentages.

The error is measured in percentage points.

A lower MAE indicates better predictive performance on the evaluated players.

The analysis reports positive, negative, or inconclusive findings rather than assuming that the proposed sensor metric improves prediction.

## Potential Practical Applications

If supported by the results, this solution could help:

- Supplement offensive-line scouting assessments.
- Evaluate direction-changing movement characteristics.
- Investigate footwork and movement recovery.
- Support pass protection training assessments.
- Identify players requiring additional film review.
- Develop position-specific movement evaluation protocols.

---

## Complete Project Architecture

    Official NFL Competition Dataset
                |
                v
    Player Selection and Data Preprocessing
                |
                v
    Combine Sensor Tracking Analysis
                |
                v
    Movement Feature Engineering
                |
                v
    Player-Level NFL Performance Matching
                |
                v
    Baseline Machine Learning Model
                |
                v
    Tracking-Enhanced Machine Learning Model
                |
                v
    Draft-Class Holdout Validation
                |
                v
    Statistical Performance Comparison
                |
                v
    Data Visualization and Research Analysis
                |
                v
    Automatic Markdown Writeup Generation

## Technologies Used

- Python 3
- Artificial Intelligence and Machine Learning
- Data Science
- Sports Analytics
- Statistical Modeling
- Feature Engineering
- Ridge Regression
- Principal Component Analysis concepts
- Signal Processing
- Bootstrap Statistical Analysis
- Data Visualization
- Kaggle Notebooks

### Python Libraries

| Library | Purpose |
|---|---|
| NumPy | Numerical and mathematical computations |
| Pandas | Dataset processing and aggregation |
| Matplotlib | Research graphs and visualizations |
| SciPy | Signal processing and statistical analysis |
| Scikit-learn | Machine learning and model evaluation |
| Pathlib | File and directory management |
| IPython | Notebook output and Markdown display |

## Mathematical and Statistical Techniques

### Ridge Regression

Ridge Regression is a regularized linear regression algorithm that penalizes excessively large model coefficients.

It is used to reduce model complexity and limit overfitting, particularly when the available research sample is relatively small.

### Principal Component Analysis

Principal Component Analysis identifies dominant patterns or directions of variation within numerical data.

The Turn & Recover project uses a dominant-axis projection to simplify the analysis of player movement trajectories.

### Median Absolute Deviation

Median Absolute Deviation is a robust statistical measure of variability.

It is used in the Beyond Top Speed project to calculate acceleration variability while reducing sensitivity to extreme measurements.

### Bootstrap Confidence Intervals

Bootstrap analysis repeatedly samples held-out players with replacement to estimate uncertainty in the observed difference between model prediction errors.

The projects use paired bootstrap comparisons to evaluate whether an apparent prediction improvement is consistent across sampled players.

These intervals represent test-sample uncertainty and do not establish causation.

### Temporal Validation

Temporal validation separates model training and testing according to time.

The 2023 and 2024 draft classes are used for primary model training, while the 2025 draft class is reserved for testing.

This approach helps reduce information leakage between training and evaluation datasets.

## Dataset

The official NFL Big Data Bowl 2027 dataset is provided through Kaggle.

Both notebooks use the following competition files:

| Dataset File | Description |
|---|---|
| players.csv | Player identification and position information |
| combine_results.csv | Traditional Combine performance measurements |
| combine_tracking.csv | Detailed sensor-based movement tracking |
| games.csv | NFL game and season information |
| player_play.csv | Individual player performance during NFL plays |

The competition dataset should be obtained directly from Kaggle and used in accordance with the competition's data-access and redistribution rules.

[Access Competition Dataset](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data)

## Project Files

| File | Description |
|---|---|
| nfl_big_data_bowl_2027_analysis.ipynb | Beyond Top Speed analysis notebook |
| nfl_2027_turn_and_recover.ipynb | Turn & Recover analysis notebook |
| nfl_big_data_bowl_2027_writeup_template.md | First project research template |
| nfl_2027_turn_and_recover_writeup.md | Second project research template |
| NFL_Thumbnail_560x280.png | First project thumbnail |
| NFL_Turn_and_Recover_560x280.png | Second project thumbnail |
| shuttle_recovery_diagram.png | Short-shuttle movement illustration |
| analysis_workflow.png | Research methodology flowchart |
| technical_appendix.pdf | Supporting technical documentation |
| technical_appendix.md | Editable technical documentation |
| NFL_Big_Data_Bowl_2027_Both_Solutions_Explained.pdf | Educational explanation of both solutions |
| README.md | Project documentation |

## Repository Structure

Suggested repository organization:

    NFL-Big-Data-Bowl-2027/
    |
    |-- notebooks/
    |   |-- nfl_big_data_bowl_2027_analysis.ipynb
    |   |-- nfl_2027_turn_and_recover.ipynb
    |
    |-- writeups/
    |   |-- nfl_big_data_bowl_2027_writeup_template.md
    |   |-- nfl_2027_turn_and_recover_writeup.md
    |
    |-- images/
    |   |-- NFL_Thumbnail_560x280.png
    |   |-- NFL_Turn_and_Recover_560x280.png
    |   |-- shuttle_recovery_diagram.png
    |   |-- analysis_workflow.png
    |
    |-- documentation/
    |   |-- technical_appendix.pdf
    |   |-- technical_appendix.md
    |   |-- NFL_Big_Data_Bowl_2027_Both_Solutions_Explained.pdf
    |
    |-- README.md

## How to Run the Project

### Step 1: Join the Competition

Visit the official NFL Big Data Bowl 2027 competition page and accept the competition rules.

### Step 2: Import the Notebook

Import either of the provided Python notebooks into Kaggle.

Each notebook represents a separate research project and can be executed independently.

### Step 3: Attach the Dataset

Use the Add Input option in Kaggle Notebook and attach the official NFL Big Data Bowl 2027 competition dataset.

### Step 4: Configure the Environment

Use the following notebook settings:

| Setting | Configuration |
|---|---|
| Language | Python |
| Accelerator | None (CPU) |
| Internet | Off |
| Environment | Default |
| Final notebook visibility | Public |

### Step 5: Execute the Notebook

Select Run All to execute every code cell.

The notebook automatically performs:

- Data loading and validation.
- Player selection.
- Sensor feature extraction.
- NFL performance matching.
- Statistical modeling.
- Model validation.
- Graph generation.
- Research writeup generation.

### Step 6: Review the Results

Inspect the generated statistics, sample sizes, validation errors, confidence intervals, and visualizations.

Verify that all conclusions are supported by the actual dataset.

### Step 7: Save the Notebook

Select Save Version followed by Save & Run All.

After successful execution, make the notebook public in accordance with the competition requirements.

### Step 8: Create the Research Writeup

Create a Kaggle Writeup and include:

- Research title.
- Project description.
- Research objective.
- Proposed methodology.
- Actual experimental results.
- Data visualizations.
- Practical applications.
- Research limitations.
- Conclusion.
- Public notebook attachment.

### Step 9: Submit the Writeup

Review the completed research report and submit it through the competition's Writeup section.

Confirm the competition's entry limits before submitting more than one research project.

[Competition Writeups](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups)

## Generated Output Files

### Beyond Top Speed

The first notebook generates research outputs in:

    /kaggle/working/nfl_analysis/

| Output File | Description |
|---|---|
| writeup_draft.md | Automatically generated research report |
| figure_1_acceleration.png | Acceleration metric visualization |
| figure_2_holdout.png | Predicted versus observed receiver separation |
| figure_3_class_errors.png | Draft-class model comparison |
| figure_4_repeatability.png | Measurement repeatability, when available |
| validation_summary.csv | Statistical evaluation results |

### Turn & Recover

The second notebook generates research outputs in:

    /kaggle/working/turn_recover/

| Output File | Description |
|---|---|
| writeup_draft.md | Automatically generated research report |
| figure_1_turn_exit.png | Two-yard recovery metric visualization |
| figure_2_sample.png | Player cohort analysis |
| figure_3_linkage.png | Movement and performance relationship, when available |
| figure_4_holdout.png | Baseline and enhanced model comparison, when sufficient data is available |
| cohort_counts.csv | Player eligibility and filtering statistics |
| validation_summary.csv | Statistical validation results |

The generated CSV files are research analysis outputs, not competition prediction submissions.

## Competition Evaluation Criteria

The NFL Big Data Bowl evaluates projects using four primary components.

| Evaluation Component | Weightage |
|---|---|
| Football Score | 30% |
| Data Science Score | 30% |
| Writeup Score | 20% |
| Data Visualization Score | 20% |
| Total | 100% |

### Football Score

Evaluates practical usefulness, football relevance, originality, and potential applications for coaches and scouts.

### Data Science Score

Evaluates statistical correctness, methodological quality, analytical innovation, and evidence supporting research conclusions.

### Writeup Score

Evaluates research motivation, clarity, organization, and accessibility.

### Data Visualization Score

Evaluates the accuracy, readability, usefulness, and originality of research visualizations.

## Submission Requirements

- The writeup must use official player tracking data.
- The research must explicitly connect Combine sensor tracking with regular-season NFL performance.
- The writeup must contain no more than 2,000 words.
- The writeup must contain fewer than 10 figures or tables.
- Visualizations must accurately represent the analysis.
- A public Kaggle notebook must be attached.
- Research findings must be supported by actual data.
- Competition track eligibility and entry limits must be respected.

The competition requires a research Writeup with an attached public notebook rather than a ZIP file or traditional prediction CSV.

## Key Features

- NFL player movement analysis.
- 10 Hz sensor tracking processing.
- Position-specific research.
- Acceleration variability estimation.
- Two-yard turn recovery estimation.
- Mathematical feature engineering.
- Player-level performance aggregation.
- Ridge Regression modeling.
- Temporal model validation.
- Bootstrap uncertainty estimation.
- Statistical sensitivity analysis.
- Automated graph generation.
- Automatic research writeup generation.
- CPU-compatible implementation.
- Reproducible Python workflow.
- No external AI API requirements.

## Learning Outcomes

This project provides practical experience in:

- Artificial Intelligence and Machine Learning.
- Data Science and Exploratory Data Analysis.
- Sports Analytics.
- Statistical Research.
- Applied Mathematics.
- Signal Processing.
- Regression Analysis.
- Feature Engineering.
- Principal Component Analysis concepts.
- Model Validation.
- Data Visualization.
- Scientific Report Writing.
- Reproducible Research.
- Real-world Problem Solving.

## Testing and Results Status

Both notebooks have been tested using synthetic datasets to evaluate the functionality of their analytical workflows.

The tests cover:

- Dataset loading.
- Sensor feature extraction.
- Player record matching.
- Statistical modeling.
- Model validation.
- Research graph generation.
- Automatic Markdown writeup generation.

Synthetic testing establishes implementation functionality but does not establish real NFL predictive performance.

Actual player-level findings, prediction errors, confidence intervals, and competition judging results must be obtained from execution against the official competition dataset.

No unverified accuracy scores, performance improvements, or research conclusions are claimed in this repository.

## Research Limitations

NFL player performance is influenced by many factors beyond physical movement characteristics.

Potential limitations include:

- Limited availability of qualifying player samples.
- Missing or incomplete tracking measurements.
- Differences in playing opportunities.
- Differences in coaching systems.
- Route selection and defensive coverage.
- Quarterback performance.
- Offensive-line assignments.
- Opposing player abilities.
- Injury and player availability.
- Year-to-year differences in sensor measurements.
- Differences between controlled drills and actual game situations.

The proposed sensor-derived metrics should be interpreted as supplementary analytical indicators rather than complete measurements of player ability.

Observed statistical associations do not establish causal relationships.

## Future Improvements

Potential future developments include:

- Advanced time-series analysis.
- Gradient Boosting Regression.
- Random Forest Regression.
- Neural network-based movement analysis.
- Route-specific receiver performance modeling.
- Opponent-adjusted pass protection analysis.
- Additional Combine movement metrics.
- Larger longitudinal player datasets.
- Player movement clustering.
- Interactive sports analytics dashboards.
- Improved statistical uncertainty modeling.
- Additional position-specific research.

These improvements represent potential future work and are not part of the current implementation.

## Ethical and Responsible AI Considerations

The analytical models are intended to support research and decision-making rather than replace professional football scouting.

Player evaluations should consider the limitations of the dataset, statistical uncertainty, contextual factors, and the potential consequences of relying on incomplete performance indicators.

The project was developed with AI assistance for educational and research purposes.

All generated code, statistical findings, visualizations, and research conclusions should be independently reviewed before publication or competition submission.

## Acknowledgments

Special thanks to:

- Kaggle
- National Football League (NFL)
- NFL Next Gen Stats
- NFL Big Data Bowl organizers
- Competition dataset contributors
- Open-source Python library developers

The official competition datasets and evaluation framework are provided by the competition organizers.

## Competition Citation

Michael Lopez, Ally Blake, Tom Bliss, Addison Howard, and Paul Mooney.

NFL Big Data Bowl 2027. Kaggle, 2026.

https://www.kaggle.com/competitions/nfl-big-data-bowl-2027

## Author

**Divyansh Deore**

Areas of Interest:

- Artificial Intelligence and Machine Learning
- Data Science
- Sports Analytics
- Quantum Computing
- Mathematical Computing
- Algorithmic Optimization
- Applied Statistical Research

## Conclusion

The NFL Big Data Bowl 2027 project demonstrates how machine learning, mathematical modeling, sensor tracking analysis, and statistical validation can be combined to investigate real-world sports performance.

The Beyond Top Speed solution explores acceleration variability and rookie wide receiver separation, while the Turn & Recover solution examines change-of-direction recovery and offensive-line pass protection.

Together, these projects investigate whether detailed movement measurements can provide useful information beyond conventional athletic testing.

The repository serves as a practical application of artificial intelligence, data science, mathematical computing, and sports analytics.

---

**Competition:** NFL Big Data Bowl 2027

**Platform:** Kaggle

**Research Projects:** Beyond Top Speed and Turn & Recover

**Developed by:** Divyansh Deore
