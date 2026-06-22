import numpy as np
import pandas as pd
import scipy.stats

class DGP2:
    def __init__(self, num_samples, num_features, num_hidden_features, correlation_X_U, gamma_star, seed):
        self.num_samples = num_samples
        self.num_features = num_features
        self.num_hidden_features = num_hidden_features
        
        if correlation_X_U == "uncorrelated":
            self.lambda_param = 1
        elif correlation_X_U == "low":
            self.lambda_param = 0.85
        elif correlation_X_U == "high":
            self.lambda_param = 0.45
            
        self.gamma_star = gamma_star
        self.ATE_star = 0.25
        
        np.random.seed(seed)
        self.Betas = np.random.uniform(1.5, 2, (self.num_features, self.num_hidden_features))
        self.Deltas = np.random.uniform(0.1, 0.5, (self.num_features, 1))

    def modify_feature_importance(self):
        self.Deltas[0] = 1.5
        self.Deltas[1] = 0.8
        self.Deltas[2] = 0.2
        self.Deltas[3] = 0.05
        self.Deltas[4] = 0.0
        self.Betas[4, :] = 0.0

    def generate_X(self):
        return np.random.uniform(-1, 1, (self.num_samples, self.num_features))
    
    # def generate_U1(self, Xs):
    #     # Scale the dot product down so it doesn't saturate the CDF
    #     u_means = (1 - self.lambda_param) * (Xs @ self.Betas / np.sqrt(self.num_features))
    #     Us_raw = np.random.normal(u_means, self.lambda_param)
        
    #     # map (-inf, inf) to (0, 1)
    #     Us = scipy.stats.norm.cdf(Us_raw)
    #     return Us

    def generate_U(self, Xs):
        # 1. Compute raw signal from X
        dot_product = Xs @ self.Betas
        
        # 2. Standardize the X-signal to variance = 1.0
        feature_std = np.std(dot_product)
        standardized_dot = dot_product / feature_std if feature_std > 1e-9 else dot_product

        # 3. Scale the X contribution by (1 - lambda)
        u_means = (1 - self.lambda_param) * standardized_dot
        
        # 4. CRITICAL ADJUSTMENT: Scale the noise (U's unique variance) 
        # so that the total variance before the CDF is exactly 1.0.
        # Total Var = Var(u_means) + Var(noise) -> (1-lambda)^2 + noise_std^2 = 1
        noise_std = np.sqrt(1 - (1 - self.lambda_param)**2)
        
        Us_raw = np.random.normal(u_means, noise_std)
        
        # 5. Map cleanly to (0, 1)
        Us = scipy.stats.norm.cdf(Us_raw)
        return Us

    def generate_T(self, Xs, Us):
        exponents = Xs @ self.Deltas + 0.5
        E_obs = 1 / (1 + np.exp(-exponents))
        O_obs = E_obs / (1 - E_obs)

        u_sample_means = np.mean(Us, axis=1, keepdims=True) 
        h_U = 2 * (u_sample_means - 0.5)

        O_true = O_obs * (self.gamma_star ** h_U)
        E_true = O_true / (1 + O_true)

        # --- CALCULATE TRUE EMPIRICAL MSM BOUNDS ---
        ratios = O_true / O_obs
        individual_gammas = np.maximum(ratios, 1.0 / ratios)
        empirical_gamma = float(np.max(individual_gammas))

        return np.random.binomial(n=1, p=E_true), E_true, empirical_gamma, h_U
    
    def generate_data(self):
        Xs = self.generate_X()
        Us = self.generate_U(Xs)
        Ts, E_true, empirical_gamma, h_U = self.generate_T(Xs, Us)

        # print(empirical_gamma)
        # print(h_U)

        df = pd.DataFrame(Xs, columns=[f'X{i}' for i in range(self.num_features)])
        df['T'] = Ts.flatten()
        df['E_true'] = E_true.flatten()
        
        return df, empirical_gamma, E_true
    
if __name__ == "__main__":
    dgp = DGP2(2000, 5, 2, "uncorrelated", 2, 1)
    data, eg = dgp.generate_data()
    print(np.sum(data['T']==1))
    print(np.sum((data['T']==0)))
    print(np.max(data['E_true']))