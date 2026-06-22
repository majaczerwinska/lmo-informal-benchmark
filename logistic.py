from sklearn import linear_model
from sklearn.model_selection import KFold, StratifiedKFold
import numpy as np
import warnings
warnings.filterwarnings("ignore")
# import statsmodels.api as sm


# def logistic_regression_statsmodels(variables, labels, fold_indices):
#     E_hat = np.zeros(len(variables))
#     f_s = 0

#     for train_index, test_index in fold_indices:
#         X_train, X_test = variables[train_index], variables[test_index]
#         T_train, T_test = labels[train_index], labels[test_index]

#         if len(np.unique(T_train)) < 2:
#             probs = np.full(len(test_index), np.mean(labels))
#             f_s += 1
#         else:
#             # statsmodels requires an explicit intercept column
#             X_train_const = sm.add_constant(X_train, has_constant='add')
#             X_test_const = sm.add_constant(X_test, has_constant='add')
            
#             # Logit model (mimics R's glm family=binomial)
#             model = sm.Logit(T_train, X_train_const)
#             result = model.fit(disp=0) # disp=0 silences the "Optimization terminated" print
            
#             probs = result.predict(X_test_const)
#             probs = np.clip(probs, 1e-9, 1-1e-9)
        
#         E_hat[test_index] = probs

#     return E_hat, f_s

def logistic_regression(variables, labels, fold_indices):

    E_hat = np.zeros(len(variables))

    # TODO no penalty to reflect the R function??
    lr = linear_model.LogisticRegression(C=1.0, solver='lbfgs', max_iter=100, tol=1e-4)

    #kf = KFold(n_splits=5,shuffle=False)
    #kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    f_s = 0

    for train_index, test_index in fold_indices:
        X_train, X_test = variables[train_index], variables[test_index]
        T_train, T_test = labels[train_index], labels[test_index]

        if len(np.unique(T_train)) < 2:
            # If the training fold is broken, we fall back to the global mean
            # for these specific test samples to avoid a crash.
            probs = np.full(len(test_index), np.mean(labels))
            f_s += 1
        else:
            lr.fit(X_train, T_train)
            probs = lr.predict_proba(X_test)[:, 1]
        
        E_hat[test_index] = probs

    return E_hat, f_s




