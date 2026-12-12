# When did British coal mine explosions slow down?

A Bayesian changepoint analysis of coal mining explosions in Great Britain, 1851 to 1962.

## Data

The dates of 191 coal mining explosions in Great Britain that killed ten or more people, from Jarrett (1979), "A note on the intervals between coal-mining disasters", Biometrika 66(1), 191-193, as corrected and distributed in the R package `boot` (data set `coal`). The CSV comes from the Rdatasets archive: https://vincentarelbundock.github.io/Rdatasets/csv/boot/coal.csv. The notebook counts explosions per calendar year, giving 112 yearly counts.

## Method

Yearly counts follow a Poisson distribution with rate lambda_1 before year tau and lambda_2 from year tau on. Both rates get Gamma(a, b) priors and tau gets a uniform prior over the years. Because the Gamma prior is conjugate, the rates integrate out and the posterior over tau is computed exactly:

p(tau | y) ∝ Γ(a + S1) / (b + k1)^(a + S1) × Γ(a + S2) / (b + k2)^(a + S2)

where S and k are the event count and number of years in each segment. The notebook also computes the Bayes factor against a single-rate model, a likelihood ratio test with a simulated null (2,000 series), Poisson dispersion checks, a prior sensitivity table and a Gibbs sampler as a check on the exact result.

## Results (all from the notebook)

1. One Poisson rate does not fit: dispersion statistic 175.5 on 111 degrees of freedom, p < 0.001. Split at 1892, neither part is overdispersed (p = 0.78 and 0.19).
2. The most likely first year of the lower rate is 1892 (posterior probability 0.245), then 1891 (0.185) and 1890 (0.143). The 95% highest-posterior set has 9 years between 1887 and 1897.
3. The rate falls from 3.06 explosions a year (95% interval 2.54 to 3.65) to 0.92 (0.71 to 1.16). The ratio is about 3.4 (2.5 to 4.5).
4. log10 Bayes factor for one step against no change: 12.2 to 12.8 across four priors. Likelihood ratio statistic 70.0; the largest of 2,000 simulated null values was 18.1.
5. All four priors give the same mode and 95% set. The Gibbs sampler matches the exact posterior to within 0.005 in every year.

## Caveats

Only explosions with ten or more deaths, binned by calendar year. The model allows a single step, so a gradual decline or several changes was not tested, and a step model will find a break even if the real change was smooth. Nothing here identifies the cause of the drop.

## Files

`coal_changepoint.ipynb` is the notebook with outputs. `build.py` and `concl.py` generate it, `cards.py` draws the four summary cards. `figures/` holds the notebook charts, `cards/` the cards, and the `results_*.csv` files hold the tables. Run with Python 3.10, numpy, pandas, scipy and matplotlib.
