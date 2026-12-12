CONCL = [r"""
## What the notebook shows

1. The 112 yearly counts (191 explosions) do not fit one Poisson rate: the dispersion statistic is 175.5 on 111 degrees of freedom (p < 0.001). Split at 1892, neither regime shows overdispersion (p = 0.78 before, p = 0.19 after), so a single step explains the extra variance well.
2. The exact posterior puts the start of the lower-rate regime most likely in 1892 (probability 0.245), with 1891 at 0.185 and 1890 at 0.143. The 95% highest-posterior set has 9 years between 1887 and 1897. The data say "around 1890", not one exact year.
3. The rate falls from about 3.06 explosions a year (95% interval 2.54 to 3.65) to about 0.92 (0.71 to 1.16), roughly 3.4 times lower (ratio interval 2.5 to 4.5).
4. The evidence for a change is overwhelming under every prior tried: log10 Bayes factor between 12.2 and 12.8. The likelihood ratio statistic is 70.0, against a simulated null whose largest value in 2,000 series was 18.1.
5. The four priors give the same mode and the same 95% set. A Gibbs sampler matches the exact posterior to within 0.005 in every year.

## Caveats

The counts are explosions with ten or more deaths, binned by calendar year, so within-year timing is ignored. The model allows exactly one step; a gradual decline or several changes was not fitted, and a step model will place a break somewhere even if the true change was smooth. The Bayes factor compares only "one step" with "no change". Nothing here identifies a cause: the timing sits near changes in mine safety law and practice in the late 1880s, but this analysis does not test any of them. The data are the corrected Jarrett series as distributed in the R `boot` package.
"""]
