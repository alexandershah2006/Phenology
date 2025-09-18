import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def generate_concentration_grid(n, bias=0.0, total_sum=1.0):
    size = n * n
    hot_idx = np.random.randint(size)
    alpha = np.ones(size)
    alpha[hot_idx] += bias * 20
    flat = np.random.dirichlet(alpha) * total_sum
    return flat.reshape((n, n))


def predator_move(pred, prey,
                  movement_rate, reproduction_rate, death_rate,
                  attack_rate=0.4, handling_time=1.0):
    pred = pred.astype(float)
    prey = prey.astype(float)
    n, m = pred.shape

    moved = np.zeros_like(pred)
    for i in range(n):
        for j in range(m):
            amt = pred[i, j]
            move_amt = amt * movement_rate
            stay_amt = amt - move_amt
            neigh = [((i + di) % n, (j + dj) % m)
                     for di in (-1, 0, 1) for dj in (-1, 0, 1)
                     if not (di == 0 and dj == 0)]
            pv = np.array([prey[ii, jj] for ii, jj in neigh])
            total_pv = pv.sum()
            if total_pv > 0:
                weights = pv / total_pv
                for w, (ii, jj) in zip(weights, neigh):
                    moved[ii, jj] += move_amt * w
            else:
                for ii, jj in neigh:
                    moved[ii, jj] += move_amt / len(neigh)
            moved[i, j] += stay_amt

    eaten = (attack_rate * moved * prey) / (1 + attack_rate * handling_time * prey)
    eaten = np.minimum(eaten, prey)
    prey -= eaten

    survivors = moved * (1 - death_rate)
    babies    = reproduction_rate * eaten
    pred_next = survivors + babies

    return pred_next, prey


def prey_move(prey,
              growth_rate, K,
              diffusion_rate, death_rate):
    prey = prey.astype(float)
    carrying = max(K, 1e-6)

    growth = growth_rate * prey * (1 - prey / carrying)
    death  = death_rate * prey
    net    = np.maximum(prey + growth - death, 0)

    n, m = net.shape
    out = np.zeros_like(net)
    for i in range(n):
        for j in range(m):
            share = net[i, j] * diffusion_rate / 9.0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni, nj = (i + di) % n, (j + dj) % m
                    out[ni, nj] += share
    out += net * (1 - diffusion_rate)
    return out


def animate_predator_prey(
    pred0, prey0, steps,
    movement_rate, reproduction_rate, pred_death_rate,
    prey_growth_rate, K, prey_diffusion_rate, prey_death_rate,
    attack_rate=0.4, handling_time=1.0,
    interval=50, show_animation=True
):
    pred = pred0.copy().astype(float)
    prey = prey0.copy().astype(float)
    hist_pred, hist_prey = [], []

    if show_animation:
        fig, (ax_p, ax_q) = plt.subplots(1, 2, figsize=(12, 5))
        im_p = ax_p.imshow(pred, cmap='hot', interpolation='nearest')
        cb_p = fig.colorbar(im_p, ax=ax_p)
        ax_p.set_title('Predators')
        ax_p.axis('off')

        im_q = ax_q.imshow(prey, cmap='hot', interpolation='nearest')
        cb_q = fig.colorbar(im_q, ax=ax_q)
        ax_q.set_title('Prey')
        ax_q.axis('off')

        turn_txt  = fig.text(0.5, 0.95, '', ha='center', fontsize=12)
        total_txt = fig.text(0.5, 0.90, '', ha='center', fontsize=10)

    def update(frame):
        nonlocal pred, prey
        prey = prey_move(prey,
                         prey_growth_rate, K,
                         prey_diffusion_rate, prey_death_rate)
        pred, prey = predator_move(pred, prey,
                                   movement_rate, reproduction_rate, pred_death_rate,
                                   attack_rate, handling_time)


        tot_p = pred.sum()
        tot_q = prey.sum()
        hist_pred.append(tot_p)
        hist_prey.append(tot_q)

        if show_animation:
            im_p.set_array(pred)
            im_p.set_clim(pred.min(), pred.max())
            cb_p.update_normal(im_p)

            im_q.set_array(prey)
            im_q.set_clim(prey.min(), prey.max())
            cb_q.update_normal(im_q)

            turn_txt.set_text(f"Turn: {frame+1} / {steps}")
            total_txt.set_text(f"Pred: {tot_p:.0f}   Prey: {tot_q:.0f}")
            return im_p, im_q, turn_txt, total_txt

        return ()

    if show_animation:
        ani = FuncAnimation(fig, update,
                            frames=range(steps),
                            interval=interval, blit=False)
        plt.tight_layout()
        plt.show()
    else:
        for i in range(steps):
            update(i)

    plt.figure(figsize=(8,5))
    plt.plot(hist_pred, 'r-', label='Predators')
    plt.plot(hist_prey, 'g-', label='Prey')
    plt.xlabel('Step')
    plt.ylabel('Population')
    plt.title('Population Over Time')
    plt.legend()
    plt.tight_layout()
    plt.show()

    return locals().get('ani', None)


if __name__ == '__main__':
    n = 100                         # Grid size: n × n
    predator_bias = 0              # Skewed predator start (hotspot)
    predator_total = 50           # Total predator “mass”
    prey_bias = 0                  # Uniform prey distribution
    prey_total = 200              # Total prey “mass”

    steps = 1000                    # Number of time steps to simulate
    movement_rate = 1              # Full dispersal
    reproduction_rate = 0.4        # Predator reproduction per prey eaten (δ = 0.8)
    pred_death_rate = 0.05          # Predator death rate (γ = 0.1)

    prey_growth_rate = 0.8         # Prey growth rate (r = 0.5)
    carrying_capacity = 0.25        # Prey carrying capacity (K)
    prey_diffusion_rate = 1        # Full diffusion (β = 1)
    prey_death_rate = 0.05          # Prey background death rate (d = 0.1)

    attack_rate = 0.75              # Holling Type II attack rate (α)
    handling_time = 0.5            # Handling time (η)

    interval = 0.1                 # Milliseconds between animation frames
    show_animation = True          # Toggle live animation on/off



    # ————————————
    # Initialize grids and run
    # ————————————


    pred0 = generate_concentration_grid(n, predator_bias, predator_total)
    prey0 = generate_concentration_grid(n, prey_bias,     prey_total)

    # TEST:
    # pred0 = np.full((n, n), predator_total / (n * n))
    # prey0 = np.full((n, n), prey_total / (n * n))

    animate_predator_prey(
        pred0, prey0, steps,
        movement_rate, reproduction_rate, pred_death_rate,
        prey_growth_rate, carrying_capacity,
        prey_diffusion_rate, prey_death_rate,
        attack_rate, handling_time,
        interval=interval,
        show_animation= True
    )
