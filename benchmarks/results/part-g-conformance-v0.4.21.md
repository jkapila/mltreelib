# Linear-leaf conformance matrix, v0.4.21

Cell = worst class over p in {5, 30} x scenario {A, B, C}; `+R` marks that some sub-cells RAISE.

| family | penalty | irls | lbfgs | ccd | cmaes | shade | nes | ga |
|---|---|---|---|---|---|---|---|---|
| gaussian | none | AGREE | CLOSE | CLOSE | DIFFER | DIFFER | DIFFER | DIFFER |
| gaussian | ridge | AGREE | CLOSE | CLOSE | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| gaussian | lasso | DIFFER | RAISES | DIFFER | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| gaussian | elastic_net | DIFFER | RAISES | DIFFER | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| gaussian | group | RAISES | RAISES | DIFFER | RAISES | RAISES | RAISES | RAISES |
| binomial | none | AGREE | CLOSE | RAISES | DIFFER | DIFFER | DIFFER | DIFFER |
| binomial | ridge | AGREE | CLOSE | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| binomial | lasso | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| binomial | elastic_net | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| binomial | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| poisson | none | AGREE | CLOSE | RAISES | DIFFER | DIFFER | DIFFER | DIFFER |
| poisson | ridge | AGREE | CLOSE | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| poisson | lasso | DIFFER | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| poisson | elastic_net | DIFFER | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| poisson | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| softmax | none | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER |
| softmax | ridge | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER |
| softmax | lasso | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER |
| softmax | elastic_net | NO-REF | NO-REF | NO-REF | NO-REF | NO-REF | NO-REF | NO-REF |
| softmax | group | RAISES | RAISES | SILENT-IGNORE | RAISES | RAISES | RAISES | RAISES |
| probit | none | AGREE | CLOSE | RAISES | DIFFER | DIFFER | DIFFER | DIFFER |
| probit | ridge | AGREE | CLOSE | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| probit | lasso | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| probit | elastic_net | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| probit | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| gamma | none | AGREE | CLOSE | RAISES | DIFFER | DIFFER | DIFFER | DIFFER |
| gamma | ridge | AGREE | CLOSE | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| gamma | lasso | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| gamma | elastic_net | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| gamma | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| tweedie | none | AGREE | CLOSE | RAISES | DIFFER | DIFFER | DIFFER | DIFFER |
| tweedie | ridge | AGREE | CLOSE | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| tweedie | lasso | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| tweedie | elastic_net | AGREE | RAISES | RAISES | SILENT-IGNORE | DIFFER | SILENT-IGNORE | DIFFER |
| tweedie | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| negative_binomial | none | CLOSE | CLOSE | CLOSE | CLOSE | CLOSE | CLOSE | CLOSE |
| negative_binomial | ridge | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER |
| negative_binomial | lasso | SILENT-IGNORE | SILENT-IGNORE | SILENT-IGNORE | SILENT-IGNORE | SILENT-IGNORE | SILENT-IGNORE | SILENT-IGNORE |
| negative_binomial | elastic_net | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER | DIFFER |
| negative_binomial | group | RAISES | RAISES | SILENT-IGNORE | RAISES | RAISES | RAISES | RAISES |

Cell counts: AGREE=20, CLOSE=21, DIFFER=102, NO-REF=7, RAISES=85, SILENT-IGNORE=45
