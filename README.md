# ML-Final-Project

The goal of this project is to predict a player's League of Legends rank from their match performance. We wanted to compare a k-nearest neighbors (k-NN) classifier implemented with NumPy against a neural network using scikit-learn. Both notebooks use the same features and train/validation/test split so their results can be compared directly.

## Approach

1. We join match statistics, summoner-match records, match details, and rank labels from four CSV tables and only keep ranked 'CLASSIC' games with a valid duration
2. Aggregate games by player while keeping players with at least 5 games. Features include average kills, deaths, assists, minions, gold, damage dealt damage taken, vision kills per minute, and win rate.
3. Predict one of ten rank tiers (Iron through Challenger). Split players into 70% training, 15% validation, and 15% test sets. We then fit the feature scaler on the training set only.
4. Select the k-NN neighbor count using validation accuracy, and train a two-hidden-layer neural network. We then evaluate each on the test set with exact rank accuracy.

## Results
The notebook outputs report these results:

| Model | Exact rank accuracy | Within one tier | Macro F1 |
| --- | ---: | ---: | ---: |
| k-NN (k = 75) | 27.02% | 52.33% | 0.1153 |
| Neural Network | 29.43% | 57.22% | 0.1231 |

The majority-class baseline shown in the k-NN notebook is 23.60% accurate (always predicting Master). The neural network performed better across all metrics, but the low macro F1 score suggests that performance varies more than expected across tiers, especially the rarer ranks. 
