# DCC-GARCH
Large-Dimensional Multivariate DCC-GARCH Models with Correlation Targeting in Python

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Workflow](#workflow)
- [Usage Example](#usage-example)
- [Models](#models)
- [Modules](#modules)
- [Scripts in Main](#scripts-in-main)
- [Requirements](#requirements)
- [References](#references)
- [License](#license)

## Overview
This repository develops an estimation framework for large-dimensional multivariate DCC-GARCH models with correlation targeting in Python. The estimation framework revolves around two main components, namely the maximum composite likelihood estimation (MCLE) method and the shrinkage estimation of large-dimensional unconditional covariance or correlation matrices.

Maximum likelihood estimation of the parameters of DCC-GARCH models proceeds in three steps. The first step is the maximum likelihood estimation of univariate GARCH models defined for each of the individual series in the dataset. The second step is the estimation of the unconditional correlation matrix of the standardized residuals obtained by devolatilizing the return series by their conditional standard deviations aka. the correlation targeting step. The third and final step is the estimation of the parameters of the DCC process via either the full-information maximum likelihood estimator or the maximum composite likelihood estimator (MCLE) based on 2-dimensional asset subsets.

The first step is straightforward as it involves the estimation of univariate GARCH models using the maximum likelihood estimator.

The estimation of the unconditional correlation matrix of the standardized residuals in the second step is based on the shrinkage estimation methodology developed by Ledoit and Wolf. Both the linear and non-linear shrinkage estimators are considered.

The third step 

## License
This product is licensed under the GNU General Public License v3.0. See the [LICENSE](LICENSE) file for details.
