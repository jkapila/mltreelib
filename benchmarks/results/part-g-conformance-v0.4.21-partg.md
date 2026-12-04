# Linear-leaf conformance matrix, v0.4.21

Cell = worst class over p in {5, 30} x scenario {A, B, C}; `+R` marks that some sub-cells RAISE.

| family | penalty | irls | lbfgs | ccd | cmaes | shade | nes | ga |
|---|---|---|---|---|---|---|---|---|
| gaussian | none | AGREE | CLOSE | CLOSE | AGREE | AGREE | AGREE | AGREE |
| gaussian | ridge | AGREE | CLOSE | CLOSE | AGREE | AGREE | AGREE | AGREE |
| gaussian | lasso | AGREE | RAISES | AGREE | AGREE | AGREE | AGREE | AGREE |
| gaussian | elastic_net | AGREE | RAISES | AGREE | AGREE | AGREE | AGREE | AGREE |
| gaussian | group | RAISES | RAISES | DIFFER | RAISES | RAISES | RAISES | RAISES |
| binomial | none | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| binomial | ridge | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| binomial | lasso | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| binomial | elastic_net | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| binomial | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| poisson | none | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| poisson | ridge | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| poisson | lasso | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| poisson | elastic_net | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| poisson | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| softmax | none | AGREE | AGREE | RAISES | RAISES | RAISES | RAISES | RAISES |
| softmax | ridge | CLOSE | CLOSE | RAISES | RAISES | RAISES | RAISES | RAISES |
| softmax | lasso | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| softmax | elastic_net | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| softmax | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| probit | none | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| probit | ridge | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| probit | lasso | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| probit | elastic_net | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| probit | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| gamma | none | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| gamma | ridge | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| gamma | lasso | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| gamma | elastic_net | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| gamma | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| tweedie | none | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| tweedie | ridge | AGREE | CLOSE | RAISES | AGREE | AGREE | AGREE | AGREE |
| tweedie | lasso | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| tweedie | elastic_net | AGREE | RAISES | RAISES | AGREE | AGREE | AGREE | AGREE |
| tweedie | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| negative_binomial | none | AGREE | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| negative_binomial | ridge | AGREE | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| negative_binomial | lasso | AGREE | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| negative_binomial | elastic_net | AGREE | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |
| negative_binomial | group | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES | RAISES |

Cell counts: AGREE=128, CLOSE=16, DIFFER=1, RAISES=135
