# M-SVN

Multistation Stein Variational Newton for bearing-only localisation and
position uncertainty quantification.

## Environment

Python 3.11.9, NumPy 2.3.5, SciPy 1.17.1 and Matplotlib 3.11.2.

The experiment scripts record the execution environment and check the
consistency of configurations, observations and results.

## Experiments

The experiments compare M-SVN, ML–FIM and CPA using a three-station
bearing-only localisation configuration.

The standard deviations of two angular measurements decrease from
2 mrad to 0.05 mrad across 12 settings, while those of the remaining four
measurements stay at 50 mrad. Each setting contains 5000 trials.
The methods share the same observations, and standard Gaussian noise
samples are reused across precision settings.

### Local covariance mismatch

This experiment examines how selectively improving angular measurement
precision affects localisation RMSE and mean NEES, and compares the
covariance reliability of the three methods.

### Position and uncertainty estimates

This experiment compares localisation RMSE, empirical coverage and mean
volume of nominal 95% ellipsoids, and Gaussian negative log-likelihood
to assess position estimates and their associated covariance matrices.

M-SVN uses 100 particles, 200 iterations, a coordinate scale of 350 m
and a kernel bandwidth of 3.

## Acknowledgement

The SVN updates follow Detommaso et al., “A Stein Variational Newton
Method” (2018), and the author implementation:
https://github.com/gianlucadetommaso/Stein-variational-samplers
