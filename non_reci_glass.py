import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.spatial import cKDTree
from tqdm import tqdm
import os


N = 12800                   # number of particles 
PHI = 0.653                 # density, N/L^2
SIZE_AVERAGE = 1.0
SIZE_DIFFERENCE = 0.2       # sigma drawn uniformly from [0.8, 1.2]
DT = 5e-3                   # integration time step
Time = 2e2                  # total time steps
MAX_STEP = 0.02             # safety-net displacement clip
FORCE_CAP = 1e4             # safety-net force cap

K = 0.12                    # non-reciprocity amplitude kappa

# np.random.seed(0)

sigma_small = SIZE_AVERAGE - SIZE_DIFFERENCE
sigma_large = SIZE_AVERAGE + SIZE_DIFFERENCE
sigma_all = np.random.uniform(sigma_small, sigma_large, size=N)
#sigma_all = np.array([1.0]*N)
R_CUTOFF_MAX = 2 ** (1 / 6) * sigma_all.max()

L = np.sqrt(N / PHI)
N_STEPS = int(Time//DT)

# orientations are permanently frozen and evenly spaced
theta_all = np.arange(N) * (2 * np.pi / N)

posx = None
posy = None


def setup():
    global posx, posy
    posx = np.random.rand(N) * L
    posy = np.random.rand(N) * L


def compute_forces(posx, posy, K):
    
    pos = np.column_stack([posx % L, posy % L])
    tree = cKDTree(pos, boxsize=[L, L])
    pairs = tree.query_pairs(r=R_CUTOFF_MAX, output_type='ndarray')
    i_idx, j_idx = pairs[:, 0], pairs[:, 1]

    dx = pos[i_idx, 0] - pos[j_idx, 0]
    dy = pos[i_idx, 1] - pos[j_idx, 1]
    dx -= L * np.round(dx / L)
    dy -= L * np.round(dy / L)
    r = np.sqrt(dx ** 2 + dy ** 2)

    sigma_ij = 0.5 * (sigma_all[i_idx] + sigma_all[j_idx])
    r_cut = (2 ** (1 / 6)) * sigma_ij
    mask = r < r_cut
    i_idx, j_idx = i_idx[mask], j_idx[mask]
    dx, dy, r, sigma_ij = dx[mask], dy[mask], r[mask], sigma_ij[mask]

    s6 = sigma_ij ** 6
    s12 = s6 ** 2
    fmag = 24 * (2 * s12 * (r ** -13) - s6 * (r ** -7))
    fmag = np.clip(fmag, -FORCE_CAP, FORCE_CAP)

    theta_i = theta_all[i_idx]
    theta_j = theta_all[j_idx]
    cos_alpha_ij = -(dx * np.cos(theta_i) + dy * np.sin(theta_i)) / r   
    cos_alpha_ji =  (dx * np.cos(theta_j) + dy * np.sin(theta_j)) / r
    mod_ij = 1 + K * cos_alpha_ij
    mod_ji = 1 + K * cos_alpha_ji

    Fix = fmag * (dx / r) * mod_ij
    Fiy = fmag * (dy / r) * mod_ij
    Fjx = fmag * (-dx / r) * mod_ji
    Fjy = fmag * (-dy / r) * mod_ji

    fx = (np.bincount(i_idx, weights=Fix, minlength=N) +
          np.bincount(j_idx, weights=Fjx, minlength=N))
    fy = (np.bincount(i_idx, weights=Fiy, minlength=N) +
          np.bincount(j_idx, weights=Fjy, minlength=N))
    return fx, fy


def go(K):
    global posx, posy

    fx_i, fy_i = compute_forces(posx, posy, K)
    fx_i = np.clip(fx_i, -FORCE_CAP, FORCE_CAP)
    fy_i = np.clip(fy_i, -FORCE_CAP, FORCE_CAP)

    dx = DT * fx_i
    dy = DT * fy_i
    step = np.sqrt(dx ** 2 + dy ** 2)
    clipped_fraction = np.mean(step > MAX_STEP)
    scale = np.minimum(1.0, MAX_STEP / np.where(step == 0, 1, step))
    dx *= scale
    dy *= scale

    posx = (posx + dx) % L
    posy = (posy + dy) % L

    vx = dx / DT
    vy = dy / DT
    vx = vx - vx.mean()
    vy = vy - vy.mean()
    ms_velocity = np.mean(vx ** 2 + vy ** 2)

    mean_force = np.sqrt(fx_i ** 2 + fy_i ** 2).mean()
    return mean_force, ms_velocity, clipped_fraction


def run(K):
    setup()
    frames = []
    velocities = []
    clip_fractions = []

    colors = np.where(sigma_all > 1.0, 'tab:blue', 'tab:orange')
    sizes = (sigma_all * 15) ** 2


    for step_i in tqdm(range(N_STEPS)):
        mean_force, ms_velocity, clipped_fraction = go(K)
        if not step_i%10:
            #frame = np.column_stack([posx, posy])
            #frames.append(frame)
            velocities.append(ms_velocity)
            clip_fractions.append(clipped_fraction)

            '''
            plt.figure(figsize=(15, 15))

            plt.scatter(frame[:, 0], frame[:, 1], c=colors, s=sizes / 20)
            plt.xlim(0, L)
            plt.ylim(0, L)
            plt.gca().set_aspect('equal')
            plt.title(f"step {step_i * DT :.3f}", fontsize=20)
            try:
                plt.savefig(f'frames/{step_i}.png')
            except FileNotFoundError:
                os.mkdir('frames')
                plt.savefig(f'frames/{step_i}.png')
            plt.close()
            '''

    #print(f"mean fraction of particles hitting MAX_STEP clip per step: {np.mean(clip_fractions):.4f}")
    return frames, velocities


if __name__ == "__main__":
    frames, velocities = run(K)
    #frames = np.array(frames)
    velocities = np.array(velocities)

    '''   
    colors = np.where(sigma_all > 1.0, 'tab:blue', 'tab:orange')
    sizes = (sigma_all * 15) ** 2

    fig = plt.figure()

    #frames = frames[::int(1/DT)]

    def animate(i):
        plt.clf()
        plt.scatter(frames[i, :, 0], frames[i, :, 1], c=colors, s=sizes / 20)
        plt.xlim(0, L)
        plt.ylim(0, L)
        plt.gca().set_aspect('equal')
        plt.title(f"step {i}")

    ani = FuncAnimation(fig, animate, frames=len(frames), interval=0)
    plt.show()
    '''

    plt.plot(velocities)
    plt.yscale('log')
    plt.xlabel('step')
    plt.ylabel(r'$|v|^2$')
    plt.show()
