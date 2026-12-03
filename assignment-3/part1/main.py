import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def model(Y_current_1, Y_current_2, dt, theta, sigma):
    theta_1, theta_2, theta_3, theta_4 = theta
    Y_next_1 = Y_current_1 + theta_3 * (Y_current_1 + Y_current_2 - (1.0 / 3.0) * (Y_current_1)**3 + theta_4)*dt + sigma * np.sqrt(dt) * np.random.normal()
    Y_next_2 = Y_current_2 - (1.0 / theta_3) * (Y_current_1 + theta_2 * Y_current_2 - theta_1) * dt
    return Y_next_1, Y_next_2



theta = [0.7, 0.8, 3.0, -0.34]
dt = 2**(-9)
T = 100

N = int(T / dt)

def plot_phase_space():
    Y1 = np.zeros(N + 1)
    Y2 = np.zeros(N + 1)
    Y1[0] = -1.9
    Y2[0] = 1.2

    sigma = 0.1

    for i in range(N):
        Y1[i + 1], Y2[i + 1] = model(Y1[i], Y2[i], dt, theta, sigma)


    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(np.arange(N + 1) * dt, Y1, label='Y1')
    plt.plot(np.arange(N + 1) * dt, Y2, label='Y2')
    plt.xlabel('Time')
    plt.ylabel('Values')
    plt.title(r'Time Series of (Y1, Y2), $\sigma=0.1$')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(Y1, Y2)
    plt.xlabel('Y1')
    plt.ylabel('Y2')
    plt.title('Phase Space Plot')
    plt.tight_layout()
    plt.savefig('phase_space_plot.png', dpi=300)
    plt.show()


#plt.figure(figsize=(10, 7))
#
#sigmas = [0.10, 0.20, 0.30, 0.40]
##sigmas = np.linspace(0.10, 0.80, 20)
#
#colors = plt.cm.Greys(np.linspace(0.85, 0.35, len(sigmas)))
##colors = ['#001D3D', '#00509D', '#0085CA', '#48CAE4']
#
#for sigma, color in zip(sigmas, colors):
#    Y1Phase = np.zeros(N + 1)
#    Y2Phase = np.zeros(N + 1)
#    Y1Phase[0] = -1.9
#    Y2Phase[0] = 1.2
#
#    for i in range(N):
#        Y1Phase[i + 1], Y2Phase[i + 1] = model(
#            Y1Phase[i], Y2Phase[i], dt, theta, sigma
#        )
#
#    plt.plot(Y1Phase, Y2Phase,
#             color=color,
#             linewidth=0.7,
#             alpha=0.7,
#             label=fr'$\sigma={sigma:.2f}$')
#
#plt.xlabel(r'$Y^1$')
#plt.ylabel(r'$Y^2$')
#plt.title('Effect of Noise on the Limit Cycle')
#plt.legend(frameon=False)
#plt.grid(alpha=0.15)
#plt.tight_layout()
#plt.show()



def plot_phase_space_multiple_sigmas():
    sigmas = [0.10, 0.20, 0.30, 0.40]
    colors = plt.cm.viridis(np.linspace(0, 1, len(sigmas)))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9),
                             sharex=True, sharey=True)

    for ax, sigma, color in zip(axes.flat, sigmas, colors):
        Y1Phase = np.zeros(N + 1)
        Y2Phase = np.zeros(N + 1)
        Y1Phase[0] = -1.9
        Y2Phase[0] = 1.2

        for i in range(N):
            Y1Phase[i + 1], Y2Phase[i + 1] = model(
                Y1Phase[i], Y2Phase[i], dt, theta, sigma
            )

        ax.plot(Y1Phase, Y2Phase,
                #color=color,
                linewidth=0.6,
                alpha=0.8)

        ax.set_title(fr'$\sigma = {sigma:.2f}$')
        ax.set_xlabel(r'$Y^1$')
        ax.set_ylabel(r'$Y^2$')
        ax.grid(alpha=0.2)

    plt.suptitle('Phase Space Trajectories for Different Noise Levels')
    plt.tight_layout()
    plt.savefig('phase_space_multiple_sigmas.png', dpi=300, bbox_inches='tight')
    plt.show()


## Question 1.2



def plot_histograms():
    sigmas = [0.10, 0.20, 0.30, 0.40]

    fig = plt.figure(figsize=(13, 10))

    for j, sigma in enumerate(sigmas):
        Y1 = np.zeros(N + 1)
        Y2 = np.zeros(N + 1)

        Y1[0] = -1.9
        Y2[0] = 1.2

        for i in range(N):
            Y1[i + 1], Y2[i + 1] = model(
                Y1[i], Y2[i], dt, theta, sigma
            )

        H, x_edges, y_edges = np.histogram2d(
            Y1, Y2,
            bins=100,
            range=[[-2.5, 2.5], [-1, 2]]
        )

        x_centers = (x_edges[:-1] + x_edges[1:]) / 2
        y_centers = (y_edges[:-1] + y_edges[1:]) / 2

        X, Y = np.meshgrid(
            x_centers, y_centers,
            indexing='ij'
        )

        # Apply logarithmic transformation
        Z = np.log1p(H)

        ax = fig.add_subplot(
            2, 2, j + 1,
            projection='3d'
        )

        surf = ax.plot_surface(
            X, Y, Z,
            cmap='Blues',
            edgecolor='none',
            rcount=100,
            ccount=100
        )

        ax.view_init(elev=35, azim=-65)

        ax.set_title(fr'$\sigma = {sigma:.2f}$')
        ax.set_xlabel(r'$Y^1$')
        ax.set_ylabel(r'$Y^2$')
        ax.set_zlabel(r'$\log(1 + \mathrm{Count})$')

        fig.colorbar(
            surf, ax=ax,
            shrink=0.5,
            pad=0.1
        )

    plt.tight_layout()
    plt.show()

def plot_heatmaps():
    sigmas = [0.10, 0.20, 0.30, 0.40]
    hist_data = []

    # First simulate and store histograms
    for sigma in sigmas:
        Y1 = np.zeros(N + 1)
        Y2 = np.zeros(N + 1)

        Y1[0] = -1.9
        Y2[0] = 1.2

        for i in range(N):
            Y1[i + 1], Y2[i + 1] = model(Y1[i], Y2[i], dt, theta, sigma)

        H, x_edges, y_edges = np.histogram2d(
            Y1, Y2,
            bins=100,
            range=[[-2.5, 2.5], [-1, 2]]
        )
        Y = np.column_stack((Y1, Y2))
        mean = np.mean(Y, axis=0)
        cov = np.cov(Y, rowvar=False)
        print(f"Sigma: {sigma:.2f}, Mean: {mean}, Covariance Matrix:\n{cov}\n")

        Z = np.log1p(H)   # log(1 + count)
        hist_data.append((sigma, Z, x_edges, y_edges))

    # Use same color scale for all plots
    vmax = max(Z.max() for _, Z, _, _ in hist_data)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)

    for ax, (sigma, Z, x_edges, y_edges) in zip(axes.flat, hist_data):
        pcm = ax.pcolormesh(
            x_edges, y_edges, Z.T,
            cmap='Blues',
            shading='auto',
            vmin=0,
            vmax=vmax
        )

        ax.set_title(fr'$\sigma = {sigma:.2f}$')
        ax.set_xlabel(r'$Y^1$')
        ax.set_ylabel(r'$Y^2$')

    fig.suptitle('Phase Space Occupancy Heatmaps', fontsize=14)
    fig.tight_layout(rect=[0, 0, 0.88, 0.95])

    cbar_ax = fig.add_axes([0.90, 0.15, 0.025, 0.70])

    fig.colorbar(
        pcm,
        cax=cbar_ax,
        label=r'$\log(1+\mathrm{Count})$'
    )

    plt.savefig('phase_space_heatmaps.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_phase_space()
plot_phase_space_multiple_sigmas()
plot_heatmaps()

