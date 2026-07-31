from multiprocessing import Pool

from non_reci_glass import run, K
import numpy as np
import matplotlib.pyplot as plt


def _run_and_summarize(kappa):
    frames, velocities = run(kappa)
    velocities = np.array(velocities)
    return kappa, velocities, np.mean(velocities[-1000:])

if __name__ == "__main__":
    vels = []
    ks = np.linspace(0.50, 1.50, 21)

    with Pool() as pool:
        results = pool.map(_run_and_summarize, ks)

    for K, velocities, mean_velocity in results:
        vels.append(mean_velocity)

        plt.plot(velocities)
        plt.yscale('log')
        plt.xlabel('step')
        plt.ylabel(r'$|v|^2$')
        plt.savefig(f'./figures/velocity_K_{K:.2f}.png', dpi=300)
        plt.close()

    plt.plot(np.linspace(0.50, 1.50, 21), vels)
    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\langle |v|^2 \rangle$')
    plt.savefig('./figures/velocity_vs_kappa.png', dpi=300)
    plt.close()