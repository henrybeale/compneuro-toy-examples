# %% [markdown]
# ## Create some tuning functions

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson

M = 50
# neuron tuning centres
prefs = np.linspace(-np.pi, np.pi, M, endpoint=False)
kappa = 2
gain = 10  # maximum tuning response


# circular tuning function
def g(x, kappa):
    return np.exp(kappa * np.cos(x) - kappa)


x = np.linspace(-np.pi, np.pi, 200)

plt.figure()
# Broadcast over neurons, then give Matplotlib one column per curve.
plt.plot(x, (gain * g(prefs[:, None] - x, kappa)).T)
plt.title("Neuron tuning")

# %% [markdown]
# ## Generate spikes

# %%
# vector of stimuli
thetas = np.linspace(-np.pi, np.pi, 100)

# get the spike rate from the model
R = gain * g(prefs[:, None] - thetas, kappa)

# sample independent Poisson spikes with model rate
spikes = np.random.poisson(R)

plt.figure(tight_layout=True)
plt.subplot(2, 1, 1)
plt.plot(prefs, R[:, 29], ".")
plt.title("Model predicted spike rates for example stimulus")

plt.subplot(2, 1, 2)
plt.plot(prefs, spikes[:, 29], ".")
plt.title("random spikes")

# %% [markdown]
# ## Bayesian decoding

# %%
# set up a dense grid of candidate orientations
ori_grid = np.linspace(-np.pi, np.pi, 1000)

# for each candidate orientation, get the predicted Poisson rate
# [neurons, orientations]
lam = gain * g(prefs[:, None] - ori_grid, kappa)

# loop over stimuli
liks = np.full((thetas.size, M, ori_grid.size), np.nan)
for n in range(thetas.size):
    # find the likelihood of the observed spike counts for each
    # candidate orientation
    for k in range(ori_grid.size):
        liks[n, :, k] = poisson.pmf(spikes[:, n], lam[:, k])

# likelihood of each neuron's observed spike count at each orientation
# [stimuli, neurons, orientations]
print(liks.shape)

# sum log likelihoods over neurons to get the joint log likelihood
# a flat prior makes the joint likelihood proportional to the posterior
log_posterior = np.log(liks).sum(axis=1)
posterior = np.exp(log_posterior) / np.exp(log_posterior).sum(
    axis=1, keepdims=True
)  # normalise to a probability distribution

# choose the most probable orientation (MAP) for each set of
# simulated spikes
ind = np.argmax(posterior, axis=1)
map_estimate = ori_grid[ind]

# or choose the orientation that minimises expected posterior loss
p = 2  # squared loss
loss = (1 - np.cos(ori_grid[:, None] - ori_grid)) ** (p / 2)

weighted_loss = posterior @ loss  # sum using matrix multiplication
ind = np.argmin(weighted_loss, axis=1)
thetaHat = ori_grid[ind]

plt.figure(figsize=(7, 8), tight_layout=True)
plt.subplot(3, 1, 1)
plt.plot(prefs, spikes[:, 29], ".")
plt.title("simulated spikes for an orientation")

plt.subplot(3, 1, 2)
plt.plot(ori_grid, np.exp(log_posterior[29, :]), label="posterior")
plt.axvline(map_estimate[29], color="r", label="MAP estimate")
plt.legend()
plt.title("posterior over the generating stimulus")

plt.subplot(3, 1, 3)
plt.plot(ori_grid, weighted_loss[29, :], label="loss surface")
plt.axvline(thetaHat[29], label="L2 estimate")
plt.legend()
plt.title("Bayes estimator")

# %% [markdown]
# ## Vectorised Bayesian decoding

# %%
# This version vectorises over stimuli and repeats the spike simulation.
# It computes the unnormalised Poisson log likelihood directly. A
# generative model of spikes provides the likelihood for estimating
# the stimulus that generated them.

sumLam = lam.sum(axis=0)  # precompute

niter = 500
thetaHats = np.full((niter, thetas.size), np.nan)
for n in range(niter):
    # sample spikes from the model
    R = gain * g(prefs[:, None] - thetas, kappa)
    Rs = np.random.poisson(R)

    # use equation for Poisson log likelihood
    loglik = Rs.T @ np.log(lam + 1e-16) - sumLam
    # numerically safe
    lik = np.exp(loglik - loglik.max(axis=1, keepdims=True))
    lik = lik / lik.sum(axis=1, keepdims=True)  # softmax normalise
    ind = np.argmin(lik @ loss, axis=1)  # argmin over Bayes estimator
    thetaHats[n, :] = ori_grid[ind]

plt.figure()
plt.subplot(1, 1, 1)
plt.scatter(np.tile(thetas, 5), thetaHats[:5, :].ravel(), marker=".")
plt.xlabel("True stimulus")
plt.ylabel("Bayes estimate from spikes")

plt.show()
