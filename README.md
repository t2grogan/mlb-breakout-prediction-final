# MLB Offensive Breakout Prediction

Predicting year-over-year change in MLB hitter wRC+ from Statcast and FanGraphs data to rank 2026 breakout candidates.

**UC Berkeley ML/AI Program Capstone** · Thomas Grogan

**Technical notebook:** [`breakout_model.ipynb`](breakout_model.ipynb) (or view it on [nbviewer](https://nbviewer.org/github/t2grogan/mlb-breakout-prediction-final/blob/main/breakout_model.ipynb))

---

## Summary of findings

- A model trained on eleven seasons of hitting data can rank hitters by how likely they are to improve next season, and the ranking holds up on seasons the model never saw during training.
- Of the 60 hitters the model put on its top-20 watch list across three held-out seasons, **48 improved the following year (80%)**, against a base rate of 45% for all qualified hitters. Because 60 picks is a small sample, that 80% is better read as a range: the 95% confidence interval runs from 68% to 88%. Even the bottom of that range beats the base rate by more than twenty points.
- The model is more reliable still at calling decline. **58 of 60** projected decliners did decline (97%, interval 89% to 99%).
- Individual forecasts are imprecise. A typical prediction misses by about 20 points of wRC+, so this is a tool for **ranking** who deserves a closer look, not for promising any single hitter a specific number.
- Three forces drive nearly every prediction: hitters drift back toward league average, hitters who got better results than their contact quality deserved give those results back, and hitters decline after about age 30.
- Applied to completed 2025 seasons, the model produced a **13-player watch list for 2026**, led by Oneil Cruz, Agustín Ramírez, Jesús Sánchez, Adley Rutschman, and Lars Nootbaar.

---

## 1. Problem statement

Every offseason, MLB front offices and fantasy managers have to decide which hitters are about to get better, and they have to decide before a pitch of the new season is thrown. Getting that call right is worth a great deal. A hitter acquired the winter before he improves costs a fraction of what the same hitter costs the winter after.

The two usual methods handle this badly. Scouting is slow and expensive and covers only the players an organization can watch closely. Last season's batting line is easy to read but misleading, because what a hitter produced mixes real skill with luck: whether a hard-hit ball found a gap or a glove, which ballparks he happened to visit, how the schedule fell.

**The goal of this project** is to turn that judgment call into a repeatable, data-driven ranking. The challenge is that year-to-year change in hitting is genuinely noisy, so the realistic target is not a precise forecast for each player but a shortlist where a spot near the top meaningfully raises the odds of improvement. **The benefit** is a cheap, fast screen that points scouting and acquisition effort at undervalued hitters before the market reprices them.

A note on the target statistic. **wRC+** (weighted Runs Created Plus) is the standard single-number summary of a hitter's offensive value. 100 is league average, each point above that is one percent better than average, and the figure is already adjusted for ballpark and run environment so hitters in Colorado and San Francisco can be compared directly. A hitter going from 95 to 120 is the kind of jump this project exists to anticipate.

---

## 2. Model outcomes or predictions

This is a **supervised regression** problem.

- **Supervised**, because every training example comes with a known right answer. For each player-season we can look up what actually happened the following year.
- **Regression** rather than classification, because the output is a number on a continuous scale rather than a category. The model predicts *how much* a hitter's wRC+ will change, not merely whether it will go up or down.

**The expected output** is a single number per hitter: the predicted change in wRC+ from the season just completed to the next one. Adding that change to the player's current wRC+ gives a projected wRC+ for the coming season. Sorting all hitters by predicted change produces the deliverable, a ranked breakout watch list.

**Formally:** target = wRC+ in year N+1 minus wRC+ in year N, predicted from statistics measured in year N and earlier.

---

## 3. Data acquisition

The project deliberately draws on **two independent sources**, because each one measures something the other does not.

**Source 1: FanGraphs batting leaderboards, 2015 to 2025.** This supplies wRC+, which the target is built from, plus offensive context that Statcast does not carry: what direction a hitter sprays the ball, his mix of ground balls and fly balls, and speed and baserunning value. The data is pulled programmatically from the FanGraphs JSON leaderboard API. The original plan was to use the `pybaseball` library, but FanGraphs now protects the pages that library scrapes behind a Cloudflare challenge, so the notebook queries the underlying API directly. A side benefit made the project simpler: the API returns each player's MLBAM identification number, which is exactly the key Baseball Savant uses, so the two sources join cleanly with no name matching required.

**Source 2: Baseball Savant Statcast leaderboard, 2015 to 2025.** This is the reason the project works at all. Statcast tracks the physical outcome of every batted ball, how hard it was hit and at what angle, independent of whether it turned into a hit. That makes it possible to measure the gap between what a hitter *deserved* and what he *got*. Savant also supplies expected statistics, plate discipline, and pitch-mix data.

Both sources cover the same eleven seasons with the same minimum of 250 plate appearances, yielding **3,488 player-seasons from each**. The merge on player identification number and season matched **3,488 of 3,488 with zero failures in either direction**, verified by an anti-join in both directions rather than assumed.

**Assessing the data's potential.** Before any modeling, each candidate statistic was correlated against the following season's change in wRC+. The chart below is the result, and it is what justified proceeding.

![Which year-N metrics predict the following season's wRC+ change](images/feature_correlations.png)

Two patterns confirmed that the data carries real signal. Current wRC+ correlates strongly **negatively** with next season's change, which is regression to the mean: the best hitters have further to fall and the worst have further to climb. More usefully, the actual-minus-expected gaps correlate negatively too. A hitter whose results outran the quality of his contact tends to give it back, and one whose results lagged his contact tends to rebound. That second pattern is the one Statcast makes measurable and the one this model is built to exploit.

---

## 4. Data preprocessing and preparation

### a. Handling missing values and inconsistencies

**Missing values were eliminated by removal rather than imputation**, because the gaps were structural rather than random.

- **Bat-tracking columns dropped.** Statcast bat-speed and swing-path tracking only went live in 2023, so twelve columns were empty for 2015 through 2022, about 73% of all rows. Filling that much missing history with estimates would have invented data. All twelve were dropped.
- **The 2020 season repaired, not discarded.** The pandemic shortened 2020 to 60 games, so a flat 250 plate appearance minimum left only 16 hitters and would have destroyed both the 2019-to-2020 and 2020-to-2021 transitions. Both sources were re-pulled for 2020 alone at a pro-rated minimum of 92 plate appearances (250 × 60/162), restoring 330 hitters. The noisier rates from that short season are noted as a limitation.
- **Redundant columns removed.** Because two sources were merged, sixteen FanGraphs columns turned out to be near-exact copies of a Savant column, and several Savant columns were arithmetic complements of each other. One member of every pair correlating above 0.95 was kept.
- **Counting statistics converted to rates.** Raw totals like hits and strikeouts confound skill with playing time, so any count with an equivalent rate column was dropped in favor of the rate. Pitch-type counts were converted to shares of total pitches seen.

After cleaning, the merged table contained **zero missing values**, verified by assertion rather than inspection.

### b. Splitting into training and test sets

The split is **by time, not at random**, and this was a deliberate design decision rather than a default.

- **Training: feature years 2015 to 2021** (1,639 player-seasons, 507 distinct hitters)
- **Testing: feature years 2022 to 2024** (693 player-seasons, 339 distinct hitters)
- **Prediction set: completed 2025 seasons** (309 hitters, no known answer yet)

A random split would have leaked the future into the past twice over. The same hitter's adjacent seasons would have landed on opposite sides of the split, and era-wide effects such as rule changes and ball construction would have propagated backward. A time-based split simulates how the tool would actually be used: fit on history, predict a season nobody has seen.

A second, subtler leak was closed inside the training data. When tuning the model, the training years were divided into validation folds **grouped by player**, so no hitter's own seasons ever appeared on both sides of a fold boundary. Without that grouping, the model would have been validated on players it had already partly memorized, which inflates the score and pushes the tuning toward settings that will not generalize.

### c. Analysis and encoding steps

No categorical encoding was required, since every input is numeric. Three engineering steps were applied instead:

1. **Trend features.** A single season is a snapshot. For six key metrics, the change from the prior season was computed, so the model can see whether a hitter's exit velocity or expected production is rising or falling. Players with no qualifying prior season receive a trend of zero plus an indicator flag, so the model can tell "flat" apart from "unknown."
2. **Age curve.** Age was encoded as distance from the age-27 peak, plus the square of that distance. The square matters. Analysis of the target by age band showed the decline is not a straight line: the median change falls from +1.0 for hitters 23 and under to -8.6 for hitters 33 and older, and the drop steepens sharply after 30. A linear model cannot bend without the squared term.
3. **Scaling deferred into the model pipeline.** Standardization was fit inside each model's pipeline on training folds only, never on the full dataset in advance, so the test years' distribution never influenced training.

The result is **67 features**: 41 from Statcast, 17 from FanGraphs, and 9 engineered.

---

## 5. Modeling

Four algorithms were compared, spanning simple to complex:

| Model | What it does | Why it was included |
|---|---|---|
| **Linear regression** | Fits one straight-line weight per feature | The honest baseline. Anything more complex has to earn its place against it. |
| **Ridge regression** | Linear, but shrinks all weights toward zero | With 67 correlated features and only 1,639 training rows, unrestrained fitting overreacts to noise. |
| **Lasso regression** | Linear, but shrinks weak weights *to* zero | Same benefit as Ridge, plus it discards features outright, leaving a shorter and more readable model. |
| **Random forest** | Averages 500 decision trees | Can capture curved relationships and interactions no straight line can. Included to test whether such structure exists here. |

**Hyperparameter tuning** was done by explicit grid search: 60 log-spaced penalty values for Ridge and Lasso, and 36 combinations of tree count, depth, leaf size, and feature sampling for the random forest. Every search used the player-grouped validation folds described above, and every search optimized the same metric that is reported in the results, so the tuning criterion and the reported score cannot disagree.

A **no-skill reference** was carried through the whole comparison: predicting the average change for every hitter, regardless of who he is. Any model that cannot beat that is worthless no matter how good its score looks in isolation.

---

## 6. Model evaluation

### The metric and why

The primary metric is **RMSE (root mean squared error)**, reported in points of wRC+.

- RMSE squares each miss before averaging, so it punishes large errors hardest. That matches the business cost. A hitter wrongly projected 40 points high takes a roster spot or a draft pick from a better bet, while being 3 points off changes no decision.
- RMSE stays in the units of the target, so a score of 20 reads directly as a typical miss of about 20 points of wRC+, with no translation needed.
- **R²** is reported alongside it as the share of variation the model explains, and train and test scores are shown together so overfitting is visible rather than hidden.

### Results

Cross-validated within the training years, then confirmed on the held-out 2022 to 2024 seasons:

| Model | CV RMSE (training years) | Test RMSE | Test R² |
|---|---|---|---|
| No-skill reference | 27.31 | 23.83 | 0.00 |
| Linear regression | 22.39 | 20.86 | 0.23 |
| Ridge regression | 22.20 | 20.49 | 0.26 |
| **Lasso regression** | 22.22 | **20.23** | **0.28** |
| Random forest | 22.86 | 20.36 | 0.27 |

**How the winner was chosen.** Cross-validation could not separate Ridge from Lasso: the two finished 0.02 apart against fold-to-fold variation near 0.9, which is a tie rather than a result. The held-out seasons broke it in the Lasso's favor. That tiebreak carries a small cost worth stating plainly, since a test set consulted during selection is no longer a perfectly clean estimate of future performance. The cost is minor here, because the two candidates were statistically indistinguishable and rank hitters almost identically, so the watch list would look substantially the same either way.

**What the comparison showed.**

- Every model beat the no-skill reference by a wide margin, so the data carries genuine predictive signal.
- The ordering among the linear models, plain regression worst and Lasso best, is exactly what a wide and highly correlated feature set predicts. Restraint beats flexibility here.
- **The random forest found nothing extra.** It fit the training years far more tightly than it generalized, RMSE 16.92 on training against 20.36 on test, which means most of the additional structure it discovered was noise. This is a useful negative result: the relationship between contact quality and future production is close enough to linear that a complicated model buys nothing.

### Evaluating what actually matters

RMSE measures the size of an average miss, but the deliverable is a ranked list, so a second evaluation was run against the real business question: **when the model puts a hitter near the top of its list, how often is it right?**

Each held-out season's hitters were ranked, the top 20 taken as that year's watch list, and the following season checked.

![The watch list roughly doubles the base rate of finding improvers](images/watchlist_hit_rate.png)

| Measure | Model | Baseline |
|---|---|---|
| Top-20 picks who improved | 48 of 60 (80%, CI 68% to 88%) | 45% base rate |
| Top-20 picks who gained 10+ points | 39 of 60 (65%) | — |
| Bottom-20 picks who declined | 58 of 60 (97%, CI 89% to 99%) | 55% base rate |
| Direction called correctly | 68% | 55% |
| Prediction within 20 points of actual | 68% | — |

The confidence intervals matter because 60 picks is a small sample. The honest reading is that the true hit rate lies somewhere between 68% and 88%, and **even the bottom of that range roughly doubles the base rate**. The edge is not an artifact of one lucky three-year stretch.

---

## Findings

**1. The model works as a ranking tool and fails as a forecasting tool, exactly as designed.** Individual predictions carry about 20 points of error. It cannot tell you that a specific hitter will gain 22 points. It can tell you which twenty hitters out of three hundred are worth a closer look, and be right about the direction roughly four times in five.

**2. Regression to the mean is the single strongest force, by a factor of two.** A hitter's current wRC+ carries a weight nearly twice the size of any other input, and it points downward: the higher you finished, the more likely you are to fall. This is not a flaw in the model. It is the correct reading of how baseball actually behaves, and it is why chasing last year's breakout so often disappoints.

**3. The luck gap is the second force, and it is the one that creates opportunity.** Hitters whose results outran the physical quality of their contact give those results back. Hitters whose results lagged their contact rebound. Statcast makes that gap measurable in a way traditional statistics cannot, and it is the mechanism behind most of the names on the watch list.

**4. Age moves the odds without deciding any case.** The aging curve is clearly present, with median change falling steadily from +1.0 for hitters 23 and under to -8.6 for those 33 and older, and steepening after 30. But the spread of outcomes within every age band dwarfs the differences between bands. Age is a tilt, not a verdict.

**5. Simple beat complex.** The best model discards a third of its inputs and fits straight lines. A tuned random forest with 36 configurations to choose from could not beat it. For this problem, the extra flexibility only fit noise.

**6. Raw rankings tilt toward part-season players, and the filter matters.** Rate statistics computed on 270 plate appearances are noisier than the same rates on 600, and a poor season the data cannot firmly vouch for is exactly what leaves room for the regression-to-the-mean term to work. The top 20 by raw predicted gain carry a median of 332 plate appearances against 484 across all hitters. Applying a quality threshold to the projected finish raises that median to 573, close to a full season, so the threshold acts as a reliability screen as well as a bar on quality.

---

## The deliverable: 2026 breakout watch list

The final model was refit on all eleven seasons and applied to the 309 hitters who completed a qualifying 2025 season. The full ranking is saved to `data/breakout_watchlist_2026.csv`.

Ranking by raw predicted gain surfaces bounce-back candidates who project to recover to merely respectable. The list below applies two thresholds instead: a **projected gain of at least 5 points** and a **projected 2026 finish of at least 110 wRC+**, comfortably above league average. These are hitters the model expects to reach genuine impact production.

| # | Player | Team | Age | 2025 wRC+ | Projected change | Projected 2026 |
|---|---|---|---|---|---|---|
| 1 | Oneil Cruz | PIT | 26 | 85.6 | +26.7 | 112.4 |
| 2 | Agustín Ramírez | MIA | 23 | 90.9 | +22.1 | 112.9 |
| 3 | Jesús Sánchez | 2 Tms | 27 | 93.4 | +21.8 | 115.2 |
| 4 | Adley Rutschman | BAL | 27 | 91.2 | +19.5 | 110.8 |
| 5 | Lars Nootbaar | STL | 27 | 96.1 | +15.2 | 111.3 |
| 6 | Miguel Vargas | CHW | 25 | 100.9 | +15.1 | 116.0 |
| 7 | Fernando Tatis Jr. | SDP | 26 | 131.3 | +7.3 | 138.6 |
| 8 | Heliot Ramos | SFG | 25 | 106.4 | +7.2 | 113.6 |
| 9 | William Contreras | MIL | 27 | 113.5 | +6.5 | 119.9 |
| 10 | Wyatt Langford | TEX | 23 | 118.2 | +6.0 | 124.2 |
| 11 | Bobby Witt Jr. | KCR | 25 | 129.7 | +5.7 | 135.4 |
| 12 | Wilyer Abreu | BOS | 26 | 110.1 | +5.7 | 115.8 |
| 13 | Jackson Merrill | SDP | 22 | 116.2 | +5.3 | 121.5 |

The list splits into two groups worth reading differently. The first six are **rebound candidates**, hitters whose 2025 results fell short of their contact quality and who project to cross into above-average production. The last seven are **already-good hitters projected to get better**, a lower-variance and less exciting group.

---

## Recommendations

**For a front office.** Use the list as a screen, not a decision. It costs nothing to run and narrows three hundred hitters to roughly a dozen, which is a manageable number to assign to pro scouting. The highest-value application is trade and free-agent targeting in the offseason window, when a hitter coming off a disappointing season is priced on his results rather than his contact quality.

**For a fantasy manager.** The rebound group is where draft-day value sits, because public rankings are anchored to last season's line. The already-good group is better used as a tiebreaker between similarly ranked players than as a reason to reach.

**For anyone using it.** Treat position on the list as the signal and the projected number as an illustration. Weight plate appearances: a hitter with a partial 2025 season carries less evidence than the same projection built on a full one. And read the bottom of the list too. The model's decline calls are its most reliable output at 97% accuracy, which makes the list at least as useful for deciding who to move on from as for deciding who to acquire.

---

## Limitations

- **Precision.** Roughly 20 points of error per prediction. Rankings, not forecasts.
- **Survivorship.** A training pair requires the hitter to qualify in both seasons, so the model never sees the players whose collapse cost them playing time. It predicts change *conditional on remaining a regular*, which suits the intended use but overstates how well it would handle true collapses.
- **Sample-size blindness.** The model treats a rate built on 260 plate appearances exactly like one built on 650. Plate appearances ride along as a feature but do not weight the fit.
- **Season-level granularity.** Injuries, role changes, and mid-season swing adjustments are invisible in season totals.
- **2020.** Rates from the 60-game season are noisier even after the pro-rated qualifier.
- **Two disclosed methodological irregularities.** The redundancy screen was measured across all modeling years rather than training years alone, and the Ridge-versus-Lasso tiebreak consulted held-out data. Both are documented in the notebook with their effects quantified, and both are small.

---

## Next steps

1. **Weight by playing time.** Weighting the fit by plate appearances, or regressing each rate toward league average in proportion to its sample size, would directly address the largest known weakness and likely improve the raw ranking most.
2. **Add uncertainty bands.** Quantile regression would attach a range to each prediction instead of a single number, which fits how the tool should actually be read.
3. **Reframe as classification.** Predicting the *probability* of a 15-point gain would map more cleanly onto the decision being made than predicting the size of the gain.
4. **Add bat-tracking features.** Statcast swing speed and attack angle were unusable here for lack of history. By roughly 2027 there should be enough seasons to include them, and they measure the mechanical changes that precede breakouts.
5. **Add within-season detail.** Monthly splits would reveal whether a hitter's season improved or deteriorated as it went, which a season total hides completely.
6. **Validate forward.** The 2026 season is in progress. Scoring this watch list against actual 2026 results is the cleanest test available and requires no new modeling.

---

## Repository contents

```
mlb-breakout-prediction-final/
├── README.md                       This file
├── breakout_model.ipynb            Full technical analysis
├── requirements.txt                Python dependencies
├── images/                         Charts embedded in this README
│   ├── feature_correlations.png
│   └── watchlist_hit_rate.png
└── data/
    ├── stats.csv                           Baseball Savant export (2015-2025)
    ├── fangraphs_batting_2015_2025.csv     Cached FanGraphs API pull
    ├── savant_2020_min92.csv               Cached 2020 pull at pro-rated qualifier
    └── breakout_watchlist_2026.csv         Output: full 309-player ranking
```

## Reproducing the analysis

```bash
pip install -r requirements.txt
jupyter notebook breakout_model.ipynb
```

Run all cells top to bottom. Both source pulls are cached in `data/`, so the notebook runs offline and reproduces every figure in this README without contacting either data provider.

---

## Data sources

- [FanGraphs](https://www.fangraphs.com/leaders/major-league) major league batting leaderboards
- [Baseball Savant](https://baseballsavant.mlb.com/leaderboard/custom) Statcast custom leaderboard
