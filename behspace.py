import os
from multiprocessing import Pool

from non_reci_glass import run, K
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('./figures', exist_ok=True)

'''
def fig2img(fig):
    from PIL import Image
    import io
    buf = io.BytesIO()
    fig.savefig(buf)
    buf.seek(0)
    return buf

def save_gif_PIL(outfile, files, fps=5, loop=0):
    from PIL import Image
    import os
    imgs = [Image.open(os.path.join('figures',file)) for file in files]
    imgs[0].save(fp=outfile, format='GIF', append_images=imgs[1:], save_all=True, duration=int(1000/fps))
'''

def _run_and_summarize(kappa):
    frames, velocities = run(kappa)
    velocities = np.array(velocities)
    return kappa, velocities, np.mean(velocities[-1000:])

if __name__ == "__main__":
    vels = []
    ks = np.linspace(0.50, 1.50, 21) # kappa values to run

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

    #save_gif_PIL("velocity_K.gif", [f"velocity_K_{K:.2f}.png" for K in ks], fps=5)