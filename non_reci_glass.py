import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from tqdm import tqdm

# -----------------------------------------------------------------------
# Simulation parameters
# -----------------------------------------------------------------------
N = 3200                   # number of particles (scale up later)
PHI = 0.653                 # N/L^2, matches the paper's largest run (N=12800, L=140 sigma)
SIZE_RATIO = 1.2            # sigma drawn uniformly from [0.8, 1.2], per the Model section
DT = 5e-3                   # integration time step
MAX_STEP = 0.02             # safety-net displacement clip -- see diagnostic printout below
FORCE_CAP = 1e4
N_STEPS = 500
K = 0.14                    # non-reciprocity amplitude kappa (paper reports kappa_c ~ 0.07)

# np.random.seed(0)  # uncomment for a reproducible run

tick = 0

# --- particle sizes: continuous uniform over [0.8, 1.2], per paper -------
sigma_small = 0.8
sigma_large = SIZE_RATIO
sigma_all = np.random.uniform(sigma_small, sigma_large, size=N)

# pairwise contact diameter sigma_ij = (sigma_i + sigma_j) / 2
SIGMA_IJ = 0.5 * (sigma_all[:, None] + sigma_all[None, :])

# --- box size from N/L^2 = PHI (matches how the paper reports density) ---
L = np.sqrt(N / PHI)


class particle:
    def __init__(self, id, x, y, sigma, theta):
        self.id = id
        self.x = x
        self.y = y
        self.sigma = sigma
        self.theta = theta


def setup():
    global particles, tick
    # orientations are permanently frozen and evenly spaced, per paper
    thetas = np.arange(N) * (2 * np.pi / N)
    particles = [particle(i, np.random.rand() * L, np.random.rand() * L, sigma_all[i], thetas[i])
                 for i in range(N)]
    tick = 0


def wca(x_diff, y_diff, ang):
    r = np.sqrt(x_diff ** 2 + y_diff ** 2)
    r[r == 0] = np.inf
    r_cutoff = 2 ** (1 / 6) * SIGMA_IJ
    mask = r < r_cutoff

    s6 = SIGMA_IJ ** 6
    s12 = s6 ** 2
    force_magnitude = np.zeros_like(r)
    force_magnitude[mask] = 24 * (2 * s12[mask] * r[mask] ** -13 - s6[mask] * r[mask] ** -7)
    force_magnitude = np.clip(force_magnitude, -FORCE_CAP, FORCE_CAP)

    # cos(alpha_ij) = (r_ji . u_i) / r_ij, using particle i's OWN orientation (Eq. 2).
    # r_ji = r_j - r_i = -(x_diff[i,j], y_diff[i,j]) since x_diff[i,j] = x_i - x_j.
    cos_i = np.cos(ang)[:, None]
    sin_i = np.sin(ang)[:, None]
    cos_alpha = -(x_diff * cos_i + y_diff * sin_i) / r
    mod = 1 + K * cos_alpha   # signed -- no abs(); this is what makes it non-reciprocal (Eq. 3)

    fx = force_magnitude * (x_diff / r) * mod
    fy = force_magnitude * (y_diff / r) * mod
    return fx, fy


def go():
    global tick
    tick += 1

    posx = np.array([p.x for p in particles])
    posy = np.array([p.y for p in particles])
    ang = np.array([p.theta for p in particles])

    x_diff = np.subtract.outer(posx, posx)
    y_diff = np.subtract.outer(posy, posy)
    x_diff -= L * np.round(x_diff / L)
    y_diff -= L * np.round(y_diff / L)

    fx, fy = wca(x_diff, y_diff, ang)

    fx_i = np.clip(fx.sum(axis=1), -FORCE_CAP, FORCE_CAP)
    fy_i = np.clip(fy.sum(axis=1), -FORCE_CAP, FORCE_CAP)

    dx = DT * fx_i
    dy = DT * fy_i
    step = np.sqrt(dx ** 2 + dy ** 2)
    clipped_fraction = np.mean(step > MAX_STEP)  # diagnostic: real clip rate (excludes the
                                                   # zero-force divide-by-zero guard below,
                                                   # which affects no actual displacement)
    scale = np.minimum(1.0, MAX_STEP / np.where(step == 0, 1, step))
    dx *= scale
    dy *= scale

    for i, p in enumerate(particles):
        p.x = (p.x + dx[i]) % L
        p.y = (p.y + dy[i]) % L

    # --- velocity in the center-of-mass frame, per paper ---
    vx = dx / DT
    vy = dy / DT
    vx = vx - vx.mean()
    vy = vy - vy.mean()
    ms_velocity = np.mean(vx ** 2 + vy ** 2)

    mean_force = np.sqrt(fx_i ** 2 + fy_i ** 2).mean()
    return particles, mean_force, ms_velocity, clipped_fraction


def run():
    setup()
    frames = []
    velocities = []
    clip_fractions = []
    for step_i in tqdm(range(N_STEPS)):
        parts, mean_force, ms_velocity, clipped_fraction = go()
        frames.append([[p.x, p.y] for p in parts])
        velocities.append(ms_velocity)
        clip_fractions.append(clipped_fraction)

    print(f"mean fraction of particles hitting MAX_STEP clip per step: {np.mean(clip_fractions):.4f}")
    return frames, velocities


if __name__ == "__main__":
    frames, velocities = run()
    frames = np.array(frames)
    velocities = np.array(velocities)

    colors = np.where(sigma_all > 1.0, 'tab:blue', 'tab:orange')
    sizes = (sigma_all * 15) ** 2

    fig = plt.figure()

    def animate(i):
        plt.clf()
        plt.scatter(frames[i, :, 0], frames[i, :, 1], c=colors, s=sizes / 20)
        plt.xlim(0, L)
        plt.ylim(0, L)
        plt.gca().set_aspect('equal')
        plt.title(f"step {i}")

    ani = FuncAnimation(fig, animate, frames=len(frames), interval=20)
    plt.show()

    plt.plot(velocities)
    plt.yscale('log')
    plt.xlabel('step')
    plt.ylabel(r'$|v|^2$ (COM frame)')
    plt.show()
