# DCC-GARCH
Large-Dimensional Multivariate DCC-GARCH Models with Correlation Targeting in Python

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Workflow](#workflow)
- [Usage Example](#usage-example)
- [DCC Class](#dcc-class)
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

The third step involves the estimation of the parameters of the DCC model via maximum likelihood. The objective function in the maximum likelihood estimation of the model parameters in the third step in the MCLE method is obtained by taking the sample average of the bivariate log-likelihoods of pairs 2-dimensional asset subsets in the dataset. The options for choosing the asset subsets are:
  1. Considering all possible pairs of 2-dimensional asset subsets $`\binom{N}{2}`$ which results in $`K=\frac{N!}{(N-2)!\times 2}`$ total pairs where $`N`$ is the dimension of the dataset.
  2. Considering only the contiguous pairs which results in $`K=N-1`$ total pairs.
Alternatively, it is possible to consider the full-information maximum likelihood estimator with $`N \times N`$ conditional covariance matrices in the likelihood function.

The repository also includes an additional fourth step in which after having obtained the estimates of the conditional covariance matrix at each re-balancing date, $`\widehat{H}_t`$, the optimization problem regarding the portfolio choice problem defined as:
```math
                    \min_{w_t} w_t^\prime \, \widehat{H}_t \, w_t  \quad \text{subject to} \quad w_t \in \mathcal{W},
```
where $`\mathcal{W}`$ denotes the set of constraints that the vector of portfolio weights $`w_t`$ must satisfy, is solved to obtain the optimal portfolio weights $`w_t`$.

>[!NOTE]
>Currently only the Gaussian likelihood function is implemented for the estimation of the parameters of the univariate GARCH processes and the parameters of the DCC model.
>
>Shrinkage estimation of the unconditional correlation matrix of the standardized returns relies on the MATLAB code developed by Olivier Ledoit and Michael Wolf which can be found both in the repository source files under /src/ and on Michael Wolf's web page at: [Link to Michael Wolf's web page at UZH](https://www.econ.uzh.ch/dam/jcr:7d6d2a27-c1c2-4173-a082-b0b5778b9366/QuEST_v027.zip).
>
>To use the MATLAB code for the shrinkage estimation of the unconditional correlation matrix it is necessary to have the MATLAB Engine API for Python installed on the system. See the [Requirements](#requirements) section for the list of required packages.

## Installation
```bash
git clone https://github.com/sr-majidi/DCC-GARCH.git
cd DCC-GARCH
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## DCC Class
The DCC Class holds the main functions for the definition and estimation of DCC-GARCH models. It is imported from `src.models.DCC`.
```python
from src.models.DCC import DCC

class DCC(likelihood: str | None = 'mle',
          target: str or callable | None = 'sample',
          dist: str | None = 'normal')
```
The class instance takes three inputs:
1. `likelihood`: This is a string indicating the likelihood method to be used for the estimation of the DCC model. The options are:
        - `mle`: Full-information maximum likelihood estimation.
        - `mcle`: Composite maximum likelihood method based on all pairs of 2-dimensional asset subsets.
        - `mscle`: Composite maximum likelihood method based on contiguous pairs of 2-dimensional asset subsets.
>[!NOTE]
>The likelihood method specified will only affect the likelihood method used for the estimation of the parameters of the DCC model. The univaraite conditional variances of the individual return series are modeled as GARCH(1,1) processes and the models are estimated via maximum likelihood with the Gaussian likelihood function.

2. `target`: This input parameter can either be a string or a callable function that 



## Requirements
- [`numpy>=2.3.0`](https://numpy.org/)
- [`pandas>=2.3.0`](https://pandas.pydata.org/)
- [`scipy>=1.16.0`](https://scipy.org/)
- [`statsmodels>=0.14.0`](https://www.statsmodels.org/)
- [`threadpoolctl>=3.5.0`](https://github.com/joblib/threadpoolctl)
- [`osqp>=1.0.0`](https://osqp.org/)
>[!NOTE]
>The package matlabengine is required for importing the QuEST function's MATLAB scripts into Python.
- [`matlabengine==24.2.*`](https://pypi.org/project/matlabengine/)

### MATLAB
Needed for the shrinkage estiamtors:
- [`MATLAB R2024b`](https://www.mathworks.com/products/matlab.html)
- [`Optimization Toolbox`](https://www.mathworks.com/products/optimization.html)

## References
- Bollerslev, T. (1986). [Generalized autoregressive conditional heteroskedasticity](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*, 31(3), 307–327.
- Engle, R. F. (2002). [Dynamic conditional correlation: A simple class of multivariate generalized autoregressive conditional heteroskedasticity models](http://www.jstor.org/stable/1392121). *Journal of Business & Economic Statistics*, 20(3), 339–350.
- Engle, R. F., Ledoit, O., & Wolf, M. (2019). [Large dynamic covariance matrices](https://doi.org/10.1080/07350015.2017.1345683). *Journal of Business & Economic Statistics*, 37(2), 363–375.
- Jegadeesh, N., & Titman, S. (1993). [Returns to buying winners and selling losers: Implications for stock market efficiency](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*, 48(1), 65–91.
- Ledoit, O., & Wolf, M. (2011). Robust performance hypothesis testing with the variance. *Wilmott Magazine*, 55, 86–89.
- Ledoit, O., & Wolf, M. (2017). [Numerical implementation of the QuEST function](https://doi.org/10.1016/j.csda.2017.06.004). *Computational Statistics & Data Analysis*, 115, 199–223.
- Pakel, C., Shephard, N., Sheppard, K., & Engle, R. F. (2021). [Fitting vast dimensional time-varying covariance models](https://doi.org/10.1080/07350015.2020.1713795). *Journal of Business & Economic Statistics*, 39(3), 652–668.
- Patton, A., Politis, D. N., & White, H. (2009). [Correction to "Automatic block-length selection for the dependent bootstrap"](https://doi.org/10.1080/07474930802459016). *Econometric Reviews*, 28(4), 372–375.
- Politis, D. N., & Romano, J. P. (1991). [A circular block-resampling procedure for stationary data](https://purl.stanford.edu/xh812zd4638). Technical report, Department of Statistics, Stanford University.
- Politis, D. N., & White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric Reviews*, 23(1), 53–70.
- Sheppard, K. (2025). *bashtage/arch* (Version 8.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.593254


## License
This product is licensed under the GNU General Public License v3.0. See the [LICENSE](LICENSE) file for details.
