import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# When did British coal mine explosions slow down? A Bayesian changepoint model

Data: the dates of 191 coal mining explosions in Great Britain that killed ten or more people, from 1851 to 1962. The series comes from Jarrett (1979), "A note on the intervals between coal-mining disasters", Biometrika 66(1), as corrected and distributed in the R package `boot` (data set `coal`). I use the CSV copy from the Rdatasets archive, `vincentarelbundock.github.io/Rdatasets/csv/boot/coal.csv`.

The question: did the yearly rate of explosions change at one point in time, and if so, when, and how sure can we be about the year? The model is the classic single-changepoint Poisson model. With conjugate priors the posterior over the changepoint year can be computed exactly, so no sampler is needed, but a Gibbs sampler is run at the end as a check.
""")
code(r"""
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.special import gammaln, logsumexp
from scipy import stats
os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)
if not os.path.exists("data/coal.csv"):
    import urllib.request
    urllib.request.urlretrieve("https://vincentarelbundock.github.io/Rdatasets/csv/boot/coal.csv", "data/coal.csv")
ev = pd.read_csv("data/coal.csv")
print("events:", len(ev), "| first:", round(ev.date.min(), 3), "| last:", round(ev.date.max(), 3))
years = np.arange(1851, 1963)
y = np.bincount(np.floor(ev.date).astype(int) - 1851, minlength=len(years))
n = len(y)
print("years:", n, "| total events:", y.sum(), "| mean per year: %.3f | variance: %.3f" % (y.mean(), y.var(ddof=1)))
print("years with zero explosions:", int((y == 0).sum()), "| max in one year:", y.max(), "in", years[y.argmax()])
for a_, b_ in [(1851, 1900), (1901, 1962)]:
    m = (years >= a_) & (years <= b_); print("%d-%d: %d events in %d years, %.3f per year" % (a_, b_, y[m].sum(), m.sum(), y[m].mean()))
""")
code(r"""
NAVY, OR_, BL, GR = "#111b2e", "#e2552f", "#2c6fbb", "#5b6b87"
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(years, y, color=NAVY, width=.85)
ax.set_xlabel("year"); ax.set_ylabel("explosions"); ax.set_title("Coal mining explosions with 10+ deaths, Great Britain, 1851-1962")
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig("figures/annual_counts.png", dpi=140); plt.show()
""")
md(r"""
## Model and equations

Let $y_t$ be the number of explosions in year $t = 1, \dots, n$ ($n = 112$). The changepoint model says the rate is $\lambda_1$ before year $\tau$ and $\lambda_2$ from year $\tau$ on:

$$y_t \mid \tau, \lambda_1, \lambda_2 \sim \begin{cases}\text{Poisson}(\lambda_1), & t < \tau\\ \text{Poisson}(\lambda_2), & t \ge \tau\end{cases}$$

Priors: $\lambda_1, \lambda_2 \sim \text{Gamma}(a, b)$ independently (shape $a$, rate $b$), and $\tau$ uniform on the years $2, \dots, n$. The base choice is $a = 1, b = 1$ (prior mean one explosion a year, an exponential prior), checked against other priors below.

Because the Gamma prior is conjugate to the Poisson, each rate integrates out in closed form. Writing $S_1(\tau)=\sum_{t<\tau} y_t$, $k_1 = \tau-1$, and $S_2, k_2$ for the rest,

$$p(y_{\text{seg}}) = \frac{b^a}{\Gamma(a)}\,\frac{\Gamma(a+S)}{(b+k)^{a+S}}\,\prod_{t\in\text{seg}}\frac{1}{y_t!},$$

so the exact posterior over the changepoint is

$$p(\tau \mid y) \propto \frac{\Gamma(a+S_1)}{(b+k_1)^{a+S_1}}\cdot\frac{\Gamma(a+S_2)}{(b+k_2)^{a+S_2}}.$$

Given $\tau$, $\lambda_1 \mid y,\tau \sim \text{Gamma}(a+S_1,\ b+k_1)$ and likewise for $\lambda_2$. The no-change model $M_0$ (one rate for all years) has marginal likelihood $p(y\mid M_0)$ from the same formula with one segment, and the Bayes factor is $\text{BF}_{10} = p(y\mid M_1)/p(y\mid M_0)$ with $p(y \mid M_1) = \frac{1}{n-1}\sum_\tau p(y\mid\tau)$.
""")
code(r"""
def log_seg(S, k, a, b):
    return a * np.log(b) - gammaln(a) + gammaln(a + S) - (a + S) * np.log(b + k)

def changepoint_posterior(y, a=1.0, b=1.0):
    n = len(y); cs = np.concatenate([[0], np.cumsum(y)]); T = np.arange(2, n + 1)   # tau = first year (1-based) of regime 2
    S1, k1 = cs[T - 1], T - 1; S2, k2 = cs[n] - S1, n - k1
    lf = -gammaln(y + 1).sum()
    ll = log_seg(S1, k1, a, b) + log_seg(S2, k2, a, b) + lf          # log p(y | tau)
    logm1 = logsumexp(ll) - np.log(n - 1)                               # uniform prior on tau
    logm0 = log_seg(cs[n], n, a, b) + lf
    post = np.exp(ll - logsumexp(ll))
    return T, post, S1, k1, S2, k2, logm1, logm0

a, b = 1.0, 1.0
T, post, S1, k1, S2, k2, logm1, logm0 = changepoint_posterior(y, a, b)
tau_year = years[T - 1]
P = pd.DataFrame({"first year of new regime": tau_year, "posterior": post}).sort_values("posterior", ascending=False)
P["cumulative"] = P.posterior.cumsum()
print(P.head(8).round(4).to_string(index=False))
mode_year = int(P.iloc[0, 0])
hpd = P[P.cumulative.shift(fill_value=0) < 0.95]
print("\nposterior mode: regime 2 starts in", mode_year, "| P(tau = mode) = %.3f" % P.iloc[0, 1])
print("95%% highest-posterior set: %d years, from %d to %d" % (len(hpd), hpd.iloc[:, 0].min(), hpd.iloc[:, 0].max()))
print("posterior mean of the first year of regime 2: %.1f" % (post @ tau_year))
print("\nlog marginal likelihood, change model M1: %.2f | no-change model M0: %.2f" % (logm1, logm0))
print("log10 Bayes factor BF10 = %.2f  (BF10 = %.3g)" % ((logm1 - logm0) / np.log(10), np.exp(logm1 - logm0)))
""")
md(r"""
## Posterior for the two rates

The marginal posterior of each rate is a mixture of Gamma distributions over $\tau$. I draw $\tau$ from $p(\tau\mid y)$ and then each $\lambda$ from its conditional Gamma, 200,000 draws.
""")
code(r"""
rng = np.random.default_rng(2026); D = 200_000
ti = rng.choice(len(T), size=D, p=post)
l1 = rng.gamma(a + S1[ti], 1 / (b + k1[ti])); l2 = rng.gamma(a + S2[ti], 1 / (b + k2[ti]))
ratio = l1 / l2
q = lambda v: np.percentile(v, [2.5, 50, 97.5])
R = pd.DataFrame({"lambda_1 (before)": q(l1), "lambda_2 (after)": q(l2), "ratio lambda_1/lambda_2": q(ratio)}, index=["2.5%", "median", "97.5%"]).T
R["mean"] = [l1.mean(), l2.mean(), ratio.mean()]
print(R.round(3)); R.to_csv("results_rates.csv")
print("\nP(lambda_2 < lambda_1 | y) = %.4f" % (l2 < l1).mean())
print("expected explosions per decade: before %.1f, after %.1f" % (10 * l1.mean(), 10 * l2.mean()))
P.sort_values("first year of new regime").to_csv("results_tau_posterior.csv", index=False)
""")
code(r"""
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [1.3, 1]}, sharex=True)
ax1.bar(years, y, color="#c7cedb", width=.85, label="explosions per year")
grid = years
lam_path = np.array([np.where(grid < tau_year[i], (a + S1[i]) / (b + k1[i]), (a + S2[i]) / (b + k2[i])) for i in range(len(T))])
mean_rate = post @ lam_path
ax1.plot(grid, mean_rate, color=OR_, lw=2.5, label="posterior mean rate")
ax1.set_ylabel("explosions"); ax1.legend(frameon=False); ax1.spines[["top", "right"]].set_visible(False)
ax1.set_title("Rate before and after the changepoint")
ax2.bar(tau_year, post, color=NAVY, width=.85)
ax2.set_ylabel("posterior probability"); ax2.set_xlabel("first year of the lower-rate regime")
ax2.set_title("Exact posterior of the changepoint year"); ax2.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/changepoint_posterior.png", dpi=140); plt.show()
""")
md(r"""
## Frequentist cross-check: likelihood ratio with a parametric bootstrap

The profile likelihood ratio statistic is $\Lambda = 2\left[\max_\tau \ell(\hat\lambda_1, \hat\lambda_2, \tau) - \ell(\hat\lambda)\right]$, with $\hat\lambda_j = S_j/k_j$. Because $\tau$ is searched over all years, $\Lambda$ does not follow a $\chi^2$ distribution, so its null distribution is simulated: 2,000 series drawn from a single Poisson rate equal to the overall mean.
""")
code(r"""
def ll_pois(S, k):   # Poisson log-likelihood at the MLE, without the y! term
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(S > 0, S * np.log(S / k) - S, 0.0)
def lr_stat(y):
    n = len(y); cs = np.concatenate([[0], np.cumsum(y)]); T_ = np.arange(2, n + 1)
    s1 = cs[T_ - 1]; s2 = cs[n] - s1
    v = ll_pois(s1, T_ - 1) + ll_pois(s2, n - T_ + 1)
    return 2 * (v.max() - ll_pois(cs[n], n)), years[T_[v.argmax()] - 1]
L_obs, tau_mle = lr_stat(y)
rng2 = np.random.default_rng(7); Bn = 2000
null = np.array([lr_stat(rng2.poisson(y.mean(), n))[0] for _ in range(Bn)])
print("observed LR statistic: %.2f at first year %d (maximum likelihood changepoint)" % (L_obs, tau_mle))
print("null LR statistics: 95th percentile %.2f, 99th %.2f, max %.2f" % (np.percentile(null, 95), np.percentile(null, 99), null.max()))
print("bootstrap p-value: %d of %d null series reach the observed value -> p < %.4f" % ((null >= L_obs).sum(), Bn, 1 / Bn if (null >= L_obs).sum() == 0 else (null >= L_obs).mean()))
""")
md(r"""
## Does the model fit? Overdispersion within each regime

A Poisson model implies variance equal to mean in each regime. The dispersion statistic $D = \sum_t (y_t - \bar y)^2/\bar y$ is compared with $\chi^2_{k-1}$, using the mode of $\tau$ to split the years. A clear excess would suggest a negative binomial model or a gradual change instead of a single step.
""")
code(r"""
m1 = years < mode_year
for name, seg in [("before %d" % mode_year, y[m1]), ("from %d" % mode_year, y[~m1]), ("all years, one rate", y)]:
    Dst = ((seg - seg.mean()) ** 2).sum() / seg.mean(); k = len(seg)
    print("%-22s years %3d  mean %.3f  var %.3f  D = %6.1f on %3d df  p = %.3f" % (name, k, seg.mean(), seg.var(ddof=1), Dst, k - 1, stats.chi2.sf(Dst, k - 1)))
""")
md(r"""
## Prior sensitivity

The changepoint posterior and especially the Bayes factor depend on the Gamma prior. Four priors are compared, from nearly flat to fairly informative.
""")
code(r"""
rows = []
for a_, b_, lab in [(1, 1, "Gamma(1, 1), base"), (0.5, 0.01, "Gamma(0.5, 0.01), nearly flat"), (2, 1, "Gamma(2, 1)"), (5, 2.5, "Gamma(5, 2.5), mean 2, tight")]:
    T_, p_, *_rest, lm1, lm0 = changepoint_posterior(y, a_, b_)
    ty = years[T_ - 1]; o = np.argsort(-p_); cum = np.cumsum(p_[o]); hp = ty[o][np.concatenate([[True], cum[:-1] < .95])]
    rows.append([lab, ty[p_.argmax()], round(p_.max(), 3), "%d-%d" % (hp.min(), hp.max()), len(hp), round(p_ @ ty, 1), round((lm1 - lm0) / np.log(10), 2)])
SENS = pd.DataFrame(rows, columns=["prior", "mode", "P(mode)", "95% set range", "years in set", "posterior mean", "log10 BF10"])
print(SENS.to_string(index=False)); SENS.to_csv("results_prior_sensitivity.csv", index=False)
""")
md(r"""
## Check with a Gibbs sampler

The exact posterior is checked against a Gibbs sampler that alternates $\lambda_1, \lambda_2 \mid \tau$ (Gamma draws) and $\tau \mid \lambda_1, \lambda_2$ (a discrete draw over all years), 20,000 iterations after 2,000 burn-in.
""")
code(r"""
rng3 = np.random.default_rng(11); cs = np.concatenate([[0], np.cumsum(y)]); Tg = np.arange(2, n + 1)
tau = n // 2; keep = []
for it in range(22000):
    s1 = cs[tau - 1]; s2 = cs[n] - s1
    L1 = rng3.gamma(a + s1, 1 / (b + tau - 1)); L2 = rng3.gamma(a + s2, 1 / (b + n - tau + 1))
    lp = cs[Tg - 1] * np.log(L1) - (Tg - 1) * L1 + (cs[n] - cs[Tg - 1]) * np.log(L2) - (n - Tg + 1) * L2
    pr = np.exp(lp - lp.max()); tau = rng3.choice(Tg, p=pr / pr.sum())
    if it >= 2000: keep.append(tau)
keep = np.array(keep); gibbs = np.array([(keep == t).mean() for t in Tg])
print("largest absolute gap between Gibbs and exact posterior over all years: %.4f" % np.abs(gibbs - post).max())
print("Gibbs mode:", years[Tg[gibbs.argmax()] - 1], "| exact mode:", mode_year)
""")
if os.path.exists("concl.py"):
    exec(open("concl.py", encoding="utf-8").read())
    for s in CONCL: md(s)
nb.cells = C
nbf.write(nb, "coal_changepoint.ipynb")
