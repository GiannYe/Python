import numpy as np
import matplotlib.pyplot as plt

def sinusoide(t, v_max = 1, frequenza = 1, t_fase = 0):
    omega = 2 * np.pi * frequenza
    phi = -1 * omega * t_fase

    return v_max * np.sin(omega * t + phi)

tempo = np.arange(1, 10, 0.1)
valori = sinusoide(tempo)

plt.plot(tempo, valori)
plt.show()