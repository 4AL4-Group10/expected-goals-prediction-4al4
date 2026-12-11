## data_processing.py

1. 1 query used to understand how the StatsBomb data is organised and what a shot event contains
2. 3 queries used to understand what format the data needs to be in for model training and to figure out model features and inputs
3. 1 query used to help explore the data and find unusual or missing values
4. 2 queries used to help plan and understand how to break the preprocessing into stages
5. 1 query used to understand how to organise the script so teammates can import it for implementation and evaluation
6. 2 queries used to help with reading a match file and pulling out the shots and labels
7. 2 queries used to understand how to calculate shot distance and angle
8. 2 queries used to understand how to check whether a defender is between the shooter and goal
9. 2 queries used to help turn the freeze frame data into useful features
10. 1 query used to understand how to handle missing values without leaking information between splits
11. 1 query used to help add competition and gender information from the matches folder
12. 2 queries used to help with combining all the matches, removing bad shots, and saving the results
13. 2 queries used to understand one-hot encoding and how to keep the same columns across splits
14. 1 query used to understand data leakage and check which fields shouldn't be model inputs
15. 1 query used to help check that the output was correct

## models.py

1. 1 query used to help determine the best baselines to use in addition to the StatsBomb xG baseline
2. 2 queries used to help create class structures for the Logistic Regression and Constant Baseline classes before using Tutorial 3 techniques to implement fitting and prediction
3. 2 queries used to fix a few issues, including using correct operators (e.g. @ instead of *) and ensuring the standard deviation could not be 0
4. 2 queries used to re-implement the same cross-entropy formula for the constant baselines, ensuring a log(0) operation is not possible
5. 1 query used to determine the best way to make hidden layers tunable with ModuleList
6. 3 queries used to help write a RandomForestModel class with the same predict_probability and cross_entropy methods as the other models
7. 2 queries used to understand why the predicted probabilities need to be clipped before taking the log in cross-entropy

## train_logistic.py
1. 1 query used to help ensure proper filtering in the data splitting part of the script and formatting based on split
2. 2 queries used to help break the training down into modules/parts
3. 3 queries used to help organise records for all models across search_hyperparameters and compare_baselines
4. 1 query used to help formulate the cross-entropy loss for the StatsBomb xG using the validation split
5. 2 queries used to help create print statements in some functions to track progress
6. 2 queries used to help with results saving and determining the best way to store data in tabular form in CSV and with joblib
7. 2 queries used to help determine and build a graph representing training cross-entropy over a given number of epochs

## train_neural.py
1. 1 query to help point out that BCEWithLogitsLoss is better option since provides greater stability. Also, mentioned extra step of adding sigmoid in evaluate function since the outputs are raw logits.
2. 3 queries to help with setting up the best configuration for early stopping for neural networks and epoch output formatting as well as history dictionary definition.
3. 4 queries to help with formatting of dictionaries and several bugs in hyperparameter search.
4. 2 queries to help set up saving models as .pt files and scaler as .pkl
5. 3 queries to help with properly setting up main with error handling and determining what the parser should container.

## evaluate.py

1. 3 queries used to summarise and interpret the pre-processing code and training code
2. 5 queries used to help recreate the test data set from the output artifacts of train.py and to explain what some lines of code do
3. 1 query used to retrieve the StatsBomb xG from the original processed dataset
4. 1 query used to help output calibration curves and loss results as a .csv
5. 3 queries used to get the loss formula for the Brier score and how to get ROC-AUC and the calibration curve with sklearn
6. 2 queries used to review the corresponding README entry for evaluation to ensure all conclusions made sense
7. 2 queries used to understand how the extendable evaluation code loads models and where new models should be added
8. 2 queries used to help load the neural network, which is saved as PyTorch weights and a scaler instead of a .joblib file, so it works with the same evaluation functions
9. 1 query used to check that every model is evaluated on the same test matches with the same metrics
10. 1 query used to compare the new results against the earlier runs to make sure they matched
11. 1 query to fix bug where models with varying APIs to predict probability were causing attribute errors during evaluation

## train_random_forest.py
1. 1 query used to understand how a random forest works
2. 4 queries used to help plan how to structure the script so it follows the same layout as train_logistic.py and reuses the same match split
3. 2 queries used to understand which random forest hyperparameters matter most (number of trees, max depth, min samples per leaf, features per split) and choose ranges for the random search
4. 1 query used to understand why very small leaves give probabilities of exactly 0 or 1 and why the search should be scored on validation cross-entropy instead of accuracy
5. 5 queries to help build out functions necessary to follow the structure layout and understanding their importance and how they fit in with the structure of the code as well as work in conjunction for the random forest model
6. 1 query used to help save the selected model, search results, config and feature importances in the same format as the other models
7. 2 queries used to understand how to make a training and validation loss graph for a random forest when there are no epochs, and how to plot loss against the number of trees
8. 1 query used to check that the selected settings and losses were reproducible with seed 42

## train_xgboost.py

1. 1 query used to get a summary of how one would go about using the xgboost python library to train an xgboost model
2. 4 queries to understand all of the hyperparameter functions, and get recommendations for default values to try for each
3. 2 queries to get complete code to add parser arguments for each hyperparameter
4. 2 queries to understand what the history returned by xgboost is and what its model.fit syntax is 
5. 1 query to build a save results method similar to that in train_logistic.py  

## export_test_predictions.py
1. 2 queries to understand what data the error analysis section would need
2. 1 query to help save every test shot's details and each model's predicted xG into one CSV

## Introduction

1. 2 queries used to request wording and formatting feedback for revision

## Related Work

1. 1 query used to understand the bibliography structure of the code and how to use it
2. 2 queries used to request formatted citations for all of the sources used

## Dataset

1. 1 query used to understand what item 1 asks for in the Dataset section
2. 1 query used to understand how StatsBomb collects its data and the terms for using it
3. 2 queries used to help write a script to count the matches, competitions and shots in the dataset
4. 1 query used to understand the different shot outcomes and how to turn them into a goal / no goal label
5. 2 queries used to help find which shots should be removed and why, like shoot-outs and off-pitch locations
6. 1 query used to understand the missing values, like shots without freeze frames and missing true/false details
7. 2 queries used to help calculate goal rates by shot type, distance and defenders in the way
8. 1 query used to understand class imbalance and why it matters for this dataset
9. 1 query used to help create the goal rate table in LaTeX
10. 1 query used to check the dataset numbers against the preprocessing output

## Results and Evaluation

1. 1 query used to understand what item 5 asks for in the Results and Evaluation section
2. 1 query used to understand how the train, validation and test split should be done
3. 1 query used to understand whether cross-validation is needed for a dataset this size
4. 2 queries used to understand why accuracy is misleading for imbalanced data and which metrics to use instead
5. 2 queries used to understand what cross-entropy, Brier score and ROC-AUC mean and how to read them
6. 1 query used to understand how the majority vote and constant probability baselines work
7. 2 queries used to help interpret the test results and compare our model to StatsBomb's xG
8. 1 query used to understand what the calibration curves show and why the high xG bins are noisy
9. 1 query used to help create the results table in LaTeX
10. 1 query used to help calculate the number of matches, shots and goals in each split and make the latex table
11. 1 query used to understand what the calibration curves show for the new models and their significance
12. 1 query used to help update the results table in LaTeX with the new models

## Implementation

1. 4 queries used to provide the equations needed to explain the section and have them returned in LaTeX form
2. 1 query used to check whether any important equations were missed for a logistic regression model with SGD
3. 1 query used to decide whether to denote each row with the subscript i or keep the notation general
4. 1 query used to determine which details of mini-batch SGD are important to discuss
5. 1 query used to phrase the element-wise operation detail correctly
6. 1 query used to fix the phrasing of the hyperparameters shown, especially the sentence on sampling learning rates
7. 1 query used to format the figure and table with the necessary details
8. 1 query to help find articles for XGBoost and Random Forest in addition to their citations in ACL format
9. 1 query listing all desired equations needed in latex format
10. 2 queries to give brief explannations based on the papers what the important features and optimizers for each are
11. 4 queries to fix phrasing and consistency errors

## Error Analysis
1. 1 query giving it the write up for this section and getting feedback on it

## Run Instructions and README Formatting
1. 3 queries to help with Run Instruction and Readme Setup

170 queries \* 4.32 g CO2 emission = 734.4 g CO2 emission
