import numpy as np
sigma_theta2 = 2
Nr = 4
sigma_d2 = 0.1
Q_n = np.diag(np.concatenate([np.full(Nr, sigma_theta2), [sigma_d2]]))
print(Q_n)
Q_n_2 = np.diag(Q_n)
print(Q_n_2)
print(np.diag(Q_n_2))