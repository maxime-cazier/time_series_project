import numpy as np
from pygsp import graphs
from scipy import sparse
from scipy.linalg import eigh
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
import time

def get_graph_from_numpy(adjacency_matrix: np.ndarray) -> graphs.Graph:
    graph = graphs.Graph(adjacency_matrix)
    graph.compute_laplacian("combinatorial")
    graph.compute_differential_operator()
    return graph

def get_line_graph(n_nodes=10) -> graphs.Graph:
    adjacency_matrix = np.eye(n_nodes)
    adjacency_matrix = np.c_[adjacency_matrix[:, -1], adjacency_matrix[:, :-1]]
    adjacency_matrix += adjacency_matrix.T
    line_graph = graphs.Graph(adjacency_matrix)
    line_graph.set_coordinates(kind="ring2D")
    line_graph.compute_laplacian("combinatorial")
    line_graph.compute_differential_operator()
    return line_graph

def get_grid_graph(n_nodes_height=10, n_nodes_width=10) -> graphs.Graph:
    g = graphs.Grid2d(n_nodes_height, n_nodes_width)
    xx, yy = np.meshgrid(np.arange(n_nodes_width), np.arange(n_nodes_height))
    coords = np.array((xx.ravel(), yy.ravel())).T
    g.set_coordinates(coords)
    g.compute_laplacian("combinatorial")
    g.compute_differential_operator()
    return g

def get_grid_with_obstacle_graph(n_node_side, r_extruded = 2) -> graphs.Graph:
    g = get_grid_graph(n_node_side, n_node_side)
    coords = g.coords
    center = coords.mean(axis=0)
    keep = ((coords - center)**2).sum(axis=1) >= r_extruded**2
    idx = np.where(keep)[0]
    remap = -np.ones(g.N, dtype=int)
    remap[idx] = np.arange(idx.size)
    W = g.W.tocoo()
    m = keep[W.row] & keep[W.col]
    A = sparse.csr_matrix((W.data[m], (remap[W.row[m]], remap[W.col[m]])), shape=(idx.size, idx.size))
    g_obs = graphs.Graph(A)
    g_obs.set_coordinates(coords[idx])
    g_obs.compute_laplacian("combinatorial")
    g_obs.compute_differential_operator()
    return g_obs

def is_connected(graph: graphs.Graph) -> bool:
    eigenvals = np.linalg.eigvalsh(np.asarray(graph.L.todense()))
    return int(np.sum(np.isclose(eigenvals, 0, atol=1e-8))) == 1

def graph_fourier_basis(graph: graphs.Graph):
    return eigh(np.asarray(graph.L.todense()))

def graph_fourier_transform(signal: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    return eigenvectors.T.dot(signal)

def graph_inverse_fourier(fourier_coeffs: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    return eigenvectors.dot(fourier_coeffs)

def graph_grad_matrice(graph: graphs.Graph) -> np.ndarray:
    return graph.D.T.toarray()

def graph_laplacian_matrice(grad: np.ndarray):
    return grad.T.dot(grad)


##############################


def temporal_fourier_basis(T: int) -> np.ndarray:
    t = np.arange(T).reshape(-1, 1)
    k = np.arange(T).reshape(1, -1)
    wk = 2*np.pi*k / T
    return wk, np.exp(1j* wk * t) / np.sqrt(T)

def temporal_fourier_transform(signal: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    return signal.dot(eigenvectors.conj())


def temporal_fast_fourier_transform(signal: np.ndarray):
    return np.fft.fft(signal, axis=1) / np.sqrt(signal.shape[1])


def temporal_inverse_fourier(fourier_coeffs: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    return fourier_coeffs.dot(eigenvectors)


def temporal_inverse_fast_fourier_transform(fourier_coeffs: np.ndarray):
    return np.fft.ifft(fourier_coeffs, axis=1) * np.sqrt(fourier_coeffs.shape[1])


def temporal_grad_matrice(T: int) -> np.ndarray:
    shift_right = np.roll(np.eye(T), 1, axis=1)
    return np.eye(T) - shift_right


def temporal_laplacian_matrice(grad: np.ndarray) -> np.ndarray:
    return grad.T.dot(grad)



##############################
def joint_fourier_basis(graph_basis, temporal_basis):
    return np.kron(temporal_basis, graph_basis)

def joint_fourier_transform(signal, graph_eigenvector, temporal_eigenvector):
    return graph_fourier_transform(temporal_fourier_transform(signal, temporal_eigenvector), graph_eigenvector)


def joint_inverse_fourier(fourier_coeffs: np.ndarray, graph_eigenvector, temporal_eigenvector):
    return graph_inverse_fourier(temporal_inverse_fourier(fourier_coeffs, temporal_eigenvector), graph_eigenvector)


def joint_grad_matrice(temp_grad, graph_grad):
    N = graph_grad.shape[1]
    T = temp_grad.shape[1]

    It = np.eye(T)
    In = np.eye(N)

    upper = np.kron(temp_grad, In)
    lower = np.kron(It, graph_grad)

    return np.concatenate((upper, lower), axis=0)


def joint_laplacian_matrice(grad):
    return grad.T.dot(grad)

###############################

def vec(X):
    N, T = X.shape[0], X.shape[1]
    return np.reshape(X, N * T, order="F")


def unvec(x, N, T):
    return np.reshape(x, (N, T), order="F")



################################

def Z_matrice(initial_x, temp_base):
    e1 = np.zeros((temp_base.shape[1], 1))
    e1[0] = 1
    u1 = temp_base @ e1

    return np.outer(np.asarray(initial_x).ravel(), u1.conj().ravel())



def build_jft_heat_variation(initial_x, graph, T, s):
    lbd, graph_eigenvector = graph_fourier_basis(graph)
    wk, temp_eigenvector = temporal_fourier_basis(T)

    assert s <= 2 / lbd.max()

    lbd = lbd.reshape(-1, 1)
    wk = wk.reshape(1, -1)
    a = (1 - s*lbd)*np.exp(-1j*wk)

    xbar = graph_fourier_transform(initial_x, graph_eigenvector)
    Z = Z_matrice(xbar, temp_eigenvector)

    ratio = np.where(np.isclose(a, 1), T, (a**T - 1)/(a - 1))
    return ratio * Z, wk, lbd


def animate_graph_signal(graph, X, output_path="signal_evolution.gif", fps=10):
    """
    This function was made with Mistral Large 4
    """
    coords = np.asarray(graph.coords)
    X = np.asarray(X)
    N, T = X.shape
    vmin, vmax = float(X.min()), float(X.max())

    figsize = (6, 5.5) if N <= 2500 else (9, 8.5)
    fig, ax = plt.subplots(figsize=figsize)

    W = graph.W.tocoo()
    edges = [[coords[i], coords[j]] for i, j in zip(W.row, W.col) if i < j]
    ax.add_collection(LineCollection(edges, colors="0.8", linewidths=1.0 if N <= 2500 else 0.4, zorder=1))

    ax.set_xlim(coords[:, 0].min() - 1, coords[:, 0].max() + 1)
    ax.set_ylim(coords[:, 1].min() - 1, coords[:, 1].max() + 1)
    ax.set_aspect("equal")
    fig.canvas.draw()

    d_min = cKDTree(coords).query(coords, k=2)[0][:, 1].min()
    p0 = ax.transData.transform((0, 0))
    p1 = ax.transData.transform((1, 0))
    points_per_unit = float(np.hypot(*(p1 - p0)))
    s = np.pi * (0.45 * d_min * points_per_unit) ** 2

    sc = ax.scatter(coords[:, 0], coords[:, 1], c=X[:, 0], cmap="viridis",
                    vmin=vmin, vmax=vmax, s=s, edgecolors="black",
                    linewidths=0.5 if N <= 2500 else 0.2, zorder=2)
    fig.colorbar(sc, ax=ax, label="amplitude du signal")
    ax.set_title(f"t = 0 / {T-1}")

    def update(t):
        sc.set_array(X[:, t])
        ax.set_title(f"t = {t} / {T-1}")
        return (sc,)

    ani = animation.FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=False)
    writer = "pillow" if output_path.lower().endswith(".gif") else "ffmpeg"
    ani.save(output_path, writer=writer, fps=fps)
    plt.close(fig)
    return output_path


def gaussian_initialisation(n_nodes, sigma = 3):
    side = int(np.ceil(np.sqrt(n_nodes)))
    graph = get_grid_graph(side, side)
    coords = graph.coords
    center = coords.mean(axis=0)
    x_initial = np.exp(-((coords - center)**2).sum(axis=1) / (2 * sigma**2))
    return graph, x_initial


def line_with_obstacle_initialisation(n_node_side, n_activated_line = 2, r_extruded = 2):
    graph = get_grid_with_obstacle_graph(n_node_side, r_extruded)
    coords = graph.coords
    y_max = coords[:, 1].max()
    x_initial = (coords[:, 1] >= y_max - n_activated_line + 1).astype(float)
    return graph, x_initial


def heat_diffusion(graph, x_initial, T = 100, s = 0.02, store_video = True, video_path = "diffusion.gif"):
    lbd, U_G = graph_fourier_basis(graph)
    wk, U_T = temporal_fourier_basis(T)
    X_hat, _, _ = build_jft_heat_variation(x_initial, graph, T, s)
    X = joint_inverse_fourier(X_hat, U_G, U_T).real

    if store_video:
        path = animate_graph_signal(graph, X, output_path=video_path, fps=10)
    return X




def build_jft_wave_variation(initial_x, graph, T, s):
    lbd, graph_eigenvector = graph_fourier_basis(graph)
    wk, temp_eigenvector = temporal_fourier_basis(T)

    assert s < 4 / lbd.max()

    lbd = lbd.reshape(-1, 1)
    wk = wk.reshape(1, -1)
    theta = np.arccos(1 - s*lbd / 2)

    t = np.arange(T)
    Ks = np.cos(theta * t) @ np.exp(-1j * wk * t[:, None])

    xbar = graph_fourier_transform(initial_x, graph_eigenvector)
    Z = Z_matrice(xbar, temp_eigenvector)

    return Ks * Z, wk, lbd


def wave_propagation(graph, x_initial, T = 100, s = 0.4, store_video = True, video_path = "wave.gif"):
    lbd, U_G = graph_fourier_basis(graph)
    wk, U_T = temporal_fourier_basis(T)
    X_hat, _, _ = build_jft_wave_variation(x_initial, graph, T, s)
    X = joint_inverse_fourier(X_hat, U_G, U_T).real

    if store_video:
        path = animate_graph_signal(graph, X, output_path=video_path, fps=10)
    return X


def show_joint_spectal_analysis(X_hat, wk, lbd, s, output_path="joint_spectrum.png"):
    """
    This function was made with Mistral Large 4
    """
    plt.figure()
    plt.pcolormesh(wk, lbd, np.log10(np.abs(X_hat) + 1e-12), shading="auto")
    plt.xlabel("ω_k"); plt.ylabel("λ_l")
    plt.colorbar(label="log10|X_hat|")
    lam = np.linspace(0, lbd.max(), 300)
    plt.plot(np.arccos(1 - s*lam/2), lam, "w--", lw=1)
    plt.plot(2*np.pi - np.arccos(1 - s*lam/2), lam, "w--", lw=1)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


#graph, x_initial = line_with_obstacle_initialisation(20, 2, 2)
#x_hat, wk, lbd = build_jft_wave_variation(x_initial, graph, 100, 0.50)
#show_joint_spectal_analysis(x_hat, wk, lbd, 0.50)





#######################
def cheytchev_coef(f_x, x, deg):
    return np.polynomial.chebyshev.chebfit(x, f_x, deg)


def chebytchev_graph_filtering(X_graph, lbd_max, L, h, deg):
    lbd = np.linspace(0, lbd_max, 1000)
    h_lbd = h(lbd)

    normalized_lbd = (2*lbd - lbd_max) / lbd_max
    normalized_L = (2/lbd_max) * L - sparse.identity(X_graph.shape[0], format="csc")
    coef = cheytchev_coef(h_lbd, normalized_lbd, deg)

    y0 = X_graph
    y1 = normalized_L @ X_graph

    result = ((coef[0]*y0) if len(coef) > 0 else 0) + ((coef[1]*y1) if len(coef) > 1 else 0)

    for i in range(2, len(coef)):
        y2 = 2* normalized_L @ y1 - y0
        result += coef[i] * y2
        y0 = y1
        y1 = y2

    return result

def fast_fourier_chebytchev(X, lbd_max, L, h, deg):
    X_bar = temporal_fast_fourier_transform(X)
    wk = 2*np.pi*np.arange(X.shape[1])/X.shape[1]

    def h_k(w):
        def method(lbd):
            return h(lbd, w)

        return method
    
    for k in range(X.shape[1]):
        X_bar[:, k] = chebytchev_graph_filtering(X_bar[:, k], lbd_max, L, h_k(wk[k]), deg)

    new_X = temporal_inverse_fast_fourier_transform(X_bar)

    return new_X



def comparaison_ffc_classic_filtering():
    s = 0.1
    T = 100
    node = 20
    graph, x_initial = line_with_obstacle_initialisation(node, 2, 2)
    N = x_initial.shape[0]

    def h(l,w):
        a = (1 - s*l)*np.exp(-1j*w)
        return np.where(np.isclose(a, 1), T, (a**T - 1)/(a - 1))

    x_hat, wk, lbd = build_jft_heat_variation(x_initial, graph, T, s)
    _, temporal_eigen = temporal_fourier_basis(T)
    _, graph_eigen = graph_fourier_basis(graph)
    X_exact = joint_inverse_fourier(x_hat, graph_eigen, temporal_eigen)


    expended_x_initial = np.zeros((N,T))
    expended_x_initial[:,0] = x_initial

    errs = []
    degs = [2, 5, 10, 20, 50, 100]
    for deg in degs:
        X_cheb = fast_fourier_chebytchev(expended_x_initial, 10, graph.L.tocsc(), h, deg)

        err = np.linalg.norm(X_cheb - X_exact) / np.linalg.norm(X_exact)
        errs.append(err)

    """This part was made with Mistral Large 4"""
    plt.figure()
    plt.semilogy(degs, errs, marker="o")
    plt.xlabel("deg")
    plt.ylabel("relative error (log scale)")
    plt.title("Error of FFC")
    plt.grid(True, which="both")
    plt.savefig("err_ffc.png")
    plt.close()


def time_comparaison_ffc_classic_filtering():
    s = 0.1
    T = 100
    deg = 50
    nodes = [10, 20, 50, 100]

    classic_way_time = []
    ffc_time = []
    Ns = []

    for node in nodes:
        print(node)
        graph, x_initial = line_with_obstacle_initialisation(node, 2, 2)
        N = x_initial.shape[0]
        Ns.append(node)

        def h(l,w):
            a = (1 - s*l)*np.exp(-1j*w)
            return np.where(np.isclose(a, 1), T, (a**T - 1)/(a - 1))
        
        timer = time.time()
        x_hat, wk, lbd = build_jft_heat_variation(x_initial, graph, T, s)
        _, temporal_eigen = temporal_fourier_basis(T)
        _, graph_eigen = graph_fourier_basis(graph)
        X_exact = joint_inverse_fourier(x_hat, graph_eigen, temporal_eigen)

        classic_way_time.append(time.time() - timer)


        expended_x_initial = np.zeros((N,T))
        expended_x_initial[:,0] = x_initial

        timer = time.time()
        X_cheb = fast_fourier_chebytchev(expended_x_initial, 10, graph.L.tocsc(), h, 50)
        ffc_time.append(time.time() - timer)


    """This part was made with Mistral Large 4"""
    plt.figure()
    plt.plot(Ns, classic_way_time, marker="o", label="classic (joint Fourier)")
    plt.plot(Ns, ffc_time, marker="s", label="FFC (Chebyshev)")
    plt.xlabel("number of nodes N")
    plt.ylabel("computation time (s)")
    plt.title("Time Comparaison with FFC")
    plt.legend()
    plt.grid(True)
    plt.savefig("time_ffc.png")
    plt.close()


time_comparaison_ffc_classic_filtering()