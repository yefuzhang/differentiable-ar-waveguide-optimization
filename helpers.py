import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def save_ckpt(path, step, optimizer, **raw_params):
    payload = {
        "step": step,
        "optimizer": optimizer.state_dict(),
        "raw_params": {k: v.detach().clone() for k, v in raw_params.items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_ckpt(path, optimizer, **raw_params):
    ckpt = torch.load(path, map_location=raw_params[next(iter(raw_params))].device)
    step = int(ckpt["step"])
    # load raw params
    with torch.no_grad():
        for k, v in raw_params.items():
            v.copy_(ckpt["raw_params"][k].to(v.device))
    # load optimizer state (IMPORTANT: after params exist)
    optimizer.load_state_dict(ckpt["optimizer"])
    return step


def sigmoid_range(z, xmin, xmax):
    return xmin + (xmax - xmin) * torch.sigmoid(z)


def inv_sigmoid_range(x, x_min, x_max, eps=1e-12):
    y = (x - x_min) / (x_max - x_min)
    y = torch.clamp(y, eps, 1.0 - eps)
    return torch.log(y / (1.0 - y))


def plot_regions(partition):
    plt.ion()
    plt.figure(figsize=(8, 6))
    ax = plt.gca()

    colors = plt.cm.tab10.colors

    for i, reg in enumerate(partition.regions):
        poly = reg.polygon_xy

        if torch.is_tensor(poly):
            poly_np = poly.detach().cpu().numpy()
        else:
            poly_np = np.array(poly)

        assert poly_np.shape[1] == 2, f"Region {i} polygon shape wrong: {poly_np.shape}"

        poly_closed = np.vstack([poly_np, poly_np[0]])

        ax.plot(poly_closed[:, 0], poly_closed[:, 1],
                color=colors[i % len(colors)],
                linewidth=2,
                label=f"Region {i}")

        cx = poly_np[:, 0].mean()
        cy = poly_np[:, 1].mean()
        ax.text(cx, cy, str(i), fontsize=12, ha='center', va='center')

    ax.set_aspect('equal')
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Top Surface Grating Regions")
    ax.legend()
    plt.grid(True)
    plt.draw()
    plt.waitforbuttonpress()


def plot_waveguide_structure(waveguide, partition):
    fig = plt.gcf()
    ax = fig.add_subplot(111, projection='3d')

    x = [waveguide.x_min, waveguide.x_max]
    y = [waveguide.y_min, waveguide.y_max]
    z = [0, waveguide.t]

    verts = [
        [[x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[0], y[1], z[0]]],
        [[x[0], y[0], z[1]], [x[1], y[0], z[1]], [x[1], y[1], z[1]], [x[0], y[1], z[1]]],
        [[x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[1], y[0], z[1]], [x[0], y[0], z[1]]],
        [[x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[1], y[1], z[1]], [x[1], y[0], z[1]]],
        [[x[1], y[1], z[0]], [x[0], y[1], z[0]], [x[0], y[1], z[1]], [x[1], y[1], z[1]]],
        [[x[0], y[1], z[0]], [x[0], y[0], z[0]], [x[0], y[0], z[1]], [x[0], y[1], z[1]]]
    ]

    glass = Poly3DCollection(verts, alpha=0.1, facecolors='gray', edgecolors='k', linewidths=0.2)
    ax.add_collection3d(glass)

    colors = ['green', 'blue', 'blue']
    for i, region in enumerate(partition.regions):
        poly_pts = region.polygon_xy.detach().cpu().numpy() if isinstance(region.polygon_xy, torch.Tensor) else region.polygon_xy

        z_top = np.full((poly_pts.shape[0], 1), waveguide.t)
        region_verts_3d = np.hstack([poly_pts, z_top])
        
        if i == 0:
            region_poly = Poly3DCollection([region_verts_3d], alpha=0.2, 
                                        facecolor=colors[0], edgecolor='black')
            ax.add_collection3d(region_poly)
        elif i < int(len(partition.regions)/2+1):
            region_poly = Poly3DCollection([region_verts_3d], alpha=0.2, 
                                        facecolor=colors[1], edgecolor='black')
            ax.add_collection3d(region_poly)
        else:
            region_poly = Poly3DCollection([region_verts_3d], alpha=0.2, 
                                        facecolor=colors[2], edgecolor='black')
            ax.add_collection3d(region_poly)
    
    # ax.set_xlim(waveguide.x_min, waveguide.x_max)
    # ax.set_ylim(waveguide.y_min, waveguide.y_max)
    ax.set_zlim(-waveguide.t, waveguide.t + 20)
    ax.set_axis_off()
    # 2. 计算三个轴实际的物理尺寸跨度
    x_range = waveguide.x_max - waveguide.x_min
    y_range = waveguide.y_max - waveguide.y_min
    z_range = ax.get_zlim()[1] - ax.get_zlim()[0] # 获取你设置的 Z 轴实际跨度

    # 3. 核心：强制 3D 盒子的视觉比例等于物理尺寸比例
    ax.set_box_aspect((x_range, y_range, z_range))
    
    plt.draw()
    plt.pause(0.01)


def normalize(v: torch.Tensor, eps=1e-12) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def point_in_convex_polygon_xy(points_xy: torch.Tensor, poly_xy: torch.Tensor) -> torch.Tensor:
    v = poly_xy
    v_next = torch.roll(v, shifts=-1, dims=0)
    edges = v_next - v

    p = points_xy[:, None, :]
    vi = v[None, :, :] 
    rel = p - vi

    cross = edges[None, :, 0]*rel[..., 1] - edges[None, :, 1]*rel[..., 0]
    inside_pos = (cross >= -1e-12).all(dim=1)
    inside_neg = (cross <=  1e-12).all(dim=1)
    return inside_pos | inside_neg


def points_in_poly(points, poly):
    x = points[:,0]
    y = points[:,1]

    n = poly.shape[0]
    inside = torch.zeros_like(x, dtype=torch.bool)

    x0 = poly[:,0]
    y0 = poly[:,1]

    x1 = torch.roll(x0, shifts=-1)
    y1 = torch.roll(y0, shifts=-1)

    for i in range(n):
        cond = ((y0[i] > y) != (y1[i] > y)) & \
               (x < (x1[i]-x0[i]) * (y - y0[i]) / (y1[i]-y0[i] + 1e-12) + x0[i])
        inside ^= cond

    return inside


def sample_points_in_polygon(poly, N, device):
    xmin = poly[:,0].min()
    xmax = poly[:,0].max()
    ymin = poly[:,1].min()
    ymax = poly[:,1].max()

    points = []
    while len(points) < N:
        M = int((N - len(points)) * 1.5) + 10
        cand = torch.zeros((M,2), device=device)
        cand[:,0] = xmin + (xmax-xmin) * torch.rand(M, device=device)
        cand[:,1] = ymin + (ymax-ymin) * torch.rand(M, device=device)

        mask = points_in_poly(cand, poly)
        valid = cand[mask]

        points.append(valid)

        points = torch.cat(points, dim=0)

    return points[:N]


def compute_eta_prob_from_J(
    m_vals: torch.Tensor,
    J_all: torch.Tensor,
    E_in: torch.Tensor,
    dir_in: torch.Tensor,
    K_xy: torch.Tensor,
    lam: torch.Tensor,
    n_in: float,
    n_out_T: float,
    eps: float = 1e-12
):
    device = J_all.device
    N = J_all.shape[0]

    n_out_R = n_in

    m_vals = m_vals.to(device=device, dtype=torch.float64)
    K_xy = K_xy.to(device=device, dtype=torch.float64)
    lam = lam.to(device=device, dtype=torch.float64)

    # E_in = E_in.to(device=device, dtype=J_all.dtype).clone()
    # dir_in = dir_in.to(device=device, dtype=torch.float64).clone()

    # Jones to field
    E_all = torch.einsum("nemij,nj->nemi", J_all, E_in)

    # Flatten to 10 channels
    E10 = E_all.reshape(N, -1, 2)

    # |E|^2
    E2 = (E10.abs()**2).sum(dim=-1)

    # Compute flux factor kz_out/kz_in = cos_out/cos_in * n_out/n_in
    cos_in = dir_in[:, 2].abs().clamp_min(eps)

    k0 = 2.0 * torch.pi / lam
    k_in = n_in * k0

    # incident tangential
    kt_in = dir_in[:, :2] * k_in[:, None]

    n_out_ev = torch.tensor([n_out_R, n_out_T], device=device, dtype=torch.float64)
    k_out = (k0[:, None] * n_out_ev[None, :])[:, :, None]

    # kt_out = kt_in + m*K
    kt_out = kt_in[:, None, None, :] + m_vals[None, None, :, None] * K_xy[None, None, None, :]
    kt_out = kt_out.expand(-1, 2, -1, -1)

    # kz_out magnitude from dispersion: kz_out = sqrt(k_out^2 - |kt_out|^2)
    kt_out2 = (kt_out**2).sum(dim=-1)
    kz_out = torch.sqrt((k_out**2 - kt_out2).clamp_min(1e-12))
    s_in = torch.where(dir_in[:, 2] >= 0, 1.0, -1.0)
    z_sign = torch.stack([-s_in, s_in], dim=1)
    kz_signed = kz_out * z_sign.unsqueeze(-1)
    kvec_out = torch.cat([kt_out, kz_signed.unsqueeze(-1)], dim=-1)
    dir_out = kvec_out / k_out.unsqueeze(-1).clamp_min(eps)
    dir10 = dir_out.reshape(N, -1, 3)

    # ratio = cos_out/cos_in * n_out/n_in
    cos_out = kz_out / k_out.clamp_min(eps)
    ratio = (cos_out / cos_in[:, None, None]) * (n_out_ev[None, :, None] / n_in)
    ratio10 = ratio.reshape(N, -1)

    # Final eta & probability
    # Ein2 = (E_in.abs()**2).sum(dim=-1).clamp_min(eps) 
    eta10 = ratio10 * E2 #/ Ein2[:, None]
    sum_eta = eta10.sum(dim=-1)
    p10 = eta10 / sum_eta.unsqueeze(-1)

    is_nan = torch.isnan(p10.mean(dim=-1))
    is_zero = (p10.abs().sum(dim=-1) == 0.0)
    invalid_mask = is_nan | is_zero
    if invalid_mask.any():
        p10[invalid_mask, :] = 0.0
        p10[invalid_mask, 2] = 1.0
        sum_eta[invalid_mask] = 0.0

    return dir10, p10, eta10, E10, sum_eta.to(torch.float64)


def calc_cv(data, dim):
    device = data.device
    mu = data.mean(dim=dim)
    sd = data.std(dim=dim, unbiased=False)
    cv = sd / (mu + 1e-15)
    cv = torch.where(mu < 1e-15, torch.as_tensor(1.0, device=device), cv)
    return cv


def evaluate_eyebox_cv_torch_9lam(
    matrix_EB: torch.Tensor,
    num_fov_x,
    num_fov_y,
    pupil_size: int = 20,
    n_epy_desired: int = 3,
    n_epx_desired: int = 3,
    spectral_weight=(0.25, 0.50, 0.25),
    alpha_intra: float = 0.05,
    eps: float = 1e-12,
):
    device, dtype = matrix_EB.device, matrix_EB.dtype
    n_lam, n_fov, ny, nx = matrix_EB.shape

    Eff = matrix_EB.sum()

    size = int(pupil_size)
    y0_list = torch.linspace(0, ny - size, n_epy_desired, device=device).round().long()
    x0_list = torch.linspace(0, nx - size, n_epx_desired, device=device).round().long()

    patches = matrix_EB.unfold(2, size, 1).index_select(2, y0_list).unfold(3, size, 1).index_select(3, x0_list)
    matrix_eye = patches.sum(dim=(-1, -2))

    n_epy, n_epx = matrix_eye.shape[2], matrix_eye.shape[3]
    n_ep = n_epy * n_epx
    weights_norm = torch.ones(n_ep, device=device, dtype=dtype) / n_ep
    center_idx = (n_epy // 2) * n_epx + n_epx // 2

    matrix_eye_flat = matrix_eye.flatten(2, 3)

    spectral_weight = torch.as_tensor(spectral_weight, device=device, dtype=dtype)
    if spectral_weight.ndim == 1:
        spectral_weight = spectral_weight[None, :].expand(3, -1)
    spectral_weight = spectral_weight / (spectral_weight.sum(dim=1, keepdim=True) + eps)

    spectral_eye = matrix_eye_flat.reshape(3, 3, n_fov, n_ep)
    rgb_eye = (spectral_eye * spectral_weight[:, :, None, None]).sum(dim=1)

    fov_maps = matrix_eye_flat.permute(0, 2, 1).reshape(n_lam * n_ep, 1, num_fov_x, num_fov_y)
    kernel = torch.ones((1, 1, 2, 2), device=device, dtype=dtype) / 4.0
    fov_maps = F.conv2d(fov_maps, kernel)

    n_fov_s = fov_maps.shape[-2] * fov_maps.shape[-1]
    spectral_fov = fov_maps.flatten(1).reshape(n_lam, n_ep, n_fov_s).reshape(3, 3, n_ep, n_fov_s)
    rgb_fov = (spectral_fov * spectral_weight[:, :, None, None]).sum(dim=1)

    cv_fov_each = calc_cv(rgb_fov, dim=2)
    CV_FoV = (cv_fov_each * weights_norm[None, :]).sum(dim=1).mean()
    CV_FoV_center = cv_fov_each[:, center_idx].mean()
    CV_FoV_uniform = cv_fov_each.mean()

    cv_inter_each = calc_cv(rgb_fov, dim=0)
    cv_inter_pos = cv_inter_each.mean(dim=1)
    CV_inter = (cv_inter_pos * weights_norm).sum()
    CV_inter_center = cv_inter_pos[center_idx]
    CV_inter_uniform = cv_inter_pos.mean()

    cv_intra_each = calc_cv(spectral_fov, dim=1)
    cv_intra_pos = cv_intra_each.mean(dim=(0, 2))
    CV_intra = (cv_intra_pos * weights_norm).sum()
    CV_intra_center = cv_intra_pos[center_idx]
    CV_intra_uniform = cv_intra_pos.mean()

    CV_color = CV_inter + alpha_intra * CV_intra
    CV_color_center = CV_inter_center + alpha_intra * CV_intra_center
    CV_color_uniform = CV_inter_uniform + alpha_intra * CV_intra_uniform

    eb_energy_rgb = rgb_eye.sum(dim=1)
    CV_EB = calc_cv(eb_energy_rgb, dim=1).mean()
    # Eff = (rgb_eye * weights_norm[None, None, :]).sum() * 3.0

    return Eff, CV_EB, CV_FoV, CV_color, CV_FoV_center, CV_FoV_uniform, CV_color_center, CV_color_uniform, CV_inter, CV_intra


def collect_eyebox_rays2(
    sim,
    Rays_model,
    rays_list,
    J_initial,
    J_tables,
    target_hits,
    num_bounces=1000,
):
    device = rays_list[0].pos.device
    target_hits = int(target_hits)

    # ------------------------------------------------------------
    # Accumulated initial ray information for successful rays
    # ------------------------------------------------------------
    pos_list = []
    dir_list = []
    E_list = []
    ray_id_list = []
    lmd_id_list = []
    state_list = []
    eff_list = []

    # Each element has shape:
    #   (n_hit_this_loop, n_step_this_loop)
    #
    # Different loops can have different n_step_this_loop because
    # forward_record trims to the last valid interaction step.
    path_table_list = []

    total_hits = 0
    loop_count = 0
    Nrays_per_loop = rays_list[0].pos.shape[0]

    while total_hits < target_hits:
        loop_count += 1

        # Keep your original one-batch-per-loop logic.
        rays_src = rays_list[loop_count - 1]

        # forward_record changes rays internally, so use a copy.
        rays_copy = rays_src.clone()

        # New forward_record output:
        #
        # eyebox_ray_idx : (n_hit,)
        # hit_path_table : (n_hit, n_step), int8, GPU
        # path_len       : (n_hit,), GPU
        #
        eyebox_ray_idx, hit_path_table, path_len = sim.forward_record(
            rays_copy,
            J_initial=J_initial,
            J_tables=J_tables,
            num_bounces=num_bounces,
        )

        nhit = eyebox_ray_idx.numel()

        # Keep your original scaling definition.
        out_ratio = nhit / Nrays_per_loop

        # Optional diagnostic:
        # print(
        #     f"Loop {loop_count}: "
        #     f"hit {nhit}, "
        #     f"accumulated {total_hits + nhit}, "
        #     f"out_ratio={out_ratio:.6g}"
        # )

        # forward_record guarantees hits in your case, but keeping this
        # avoids a later indexing error if a random batch ever yields zero.
        if nhit == 0:
            continue

        # --------------------------------------------------------
        # eyebox_ray_idx is already on GPU and refers to the original
        # ray index inside rays_src.
        # --------------------------------------------------------
        hit_idx = eyebox_ray_idx.to(
            device=device,
            dtype=torch.long,
        )

        # Collect the INITIAL state of each successful ray.
        #
        # This is important: later replay starts from this original
        # source ray state and uses hit_path_table deterministically.
        pos_list.append(rays_src.pos[hit_idx].detach().clone())
        dir_list.append(rays_src.dir[hit_idx].detach().clone())
        E_list.append(rays_src.E[hit_idx].detach().clone())
        ray_id_list.append(rays_src.ray_id[hit_idx].detach().clone())
        lmd_id_list.append(rays_src.lmd_id[hit_idx].detach().clone())
        state_list.append(rays_src.state[hit_idx].detach().clone())

        # Preserve your original efficiency scaling.
        eff_list.append(
            rays_src.eff[hit_idx].detach().clone() * out_ratio
        )

        # Row i of this table corresponds exactly to row i of all
        # tensors appended above.
        path_table_list.append(hit_path_table.detach().clone())

        total_hits += nhit
        torch.cuda.empty_cache()

    # ============================================================
    # Concatenate all successful source rays
    # ============================================================
    pos = torch.cat(pos_list, dim=0)
    direction = torch.cat(dir_list, dim=0)
    E = torch.cat(E_list, dim=0)
    ray_id = torch.cat(ray_id_list, dim=0)
    lmd_id = torch.cat(lmd_id_list, dim=0)
    state = torch.cat(state_list, dim=0)
    eff = torch.cat(eff_list, dim=0)

    # ============================================================
    # Pad path tables to the same width, then concatenate
    # ============================================================
    max_path_steps = max(
        path_table.shape[1]
        for path_table in path_table_list
    )

    padded_path_table_list = []

    for path_table in path_table_list:
        current_steps = path_table.shape[1]

        if current_steps < max_path_steps:
            pad_width = max_path_steps - current_steps

            pad = torch.full(
                (path_table.shape[0], pad_width),
                -1,
                dtype=path_table.dtype,
                device=device,
            )

            path_table = torch.cat(
                [path_table, pad],
                dim=1,
            )

        padded_path_table_list.append(path_table)

    # Shape:
    #   (n_all_hit, max_path_steps)
    #
    # Each row corresponds to the same row in pos, direction, E,
    # ray_id, lmd_id, state, and eff.
    hit_path_table = torch.cat(
        padded_path_table_list,
        dim=0,
    )

    # ============================================================
    # Randomly retain target_hits rays if accumulated too many
    # ============================================================
    n_all = pos.shape[0]

    if n_all > target_hits:
        keep = torch.randperm(
            n_all,
            device=device,
        )[:target_hits]

        pos = pos[keep]
        direction = direction[keep]
        E = E[keep]
        ray_id = ray_id[keep]
        lmd_id = lmd_id[keep]
        state = state[keep]
        eff = eff[keep]

        # Crucial: apply the identical random selection to paths.
        hit_path_table = hit_path_table[keep]

    # Number of actual grating interactions for each retained ray.
    #
    # This includes IC because column 0 is the IC selection.
    path_len = (hit_path_table >= 0).sum(dim=1)

    rays_hit = Rays_model(
        pos=pos,
        dir=direction,
        E=E,
        ray_id=ray_id,
        lmd_id=lmd_id,
        state=state,
        eff=eff,
    ).to(device=device)

    return rays_hit, hit_path_table, path_len


def normalize_zero_mean_maxabs_torch(v):
    v = torch.as_tensor(v)
    v = v - v.mean()
    vmax = v.abs().max()
    return v / vmax


def make_mesh_basis_torch(
    num_x: int,
    num_y: int,
    mesh_coords,
    y_positive_up: bool = True,
):
    coords = torch.as_tensor(mesh_coords)

    ix = coords[:, 0]
    iy = coords[:, 1]

    # Mesh-center coordinates
    x_mesh = (2.0 * ix - 1.0 - num_x) / num_x

    if y_positive_up:
        y_mesh = (num_y + 1.0 - 2.0 * iy) / num_y
    else:
        y_mesh = (2.0 * iy - 1.0 - num_y) / num_y

    b0 = torch.ones_like(x_mesh)

    bx = normalize_zero_mean_maxabs_torch(x_mesh)
    by = normalize_zero_mean_maxabs_torch(y_mesh)

    bxx = normalize_zero_mean_maxabs_torch(x_mesh.square())
    byy = normalize_zero_mean_maxabs_torch(y_mesh.square())
    bxy = normalize_zero_mean_maxabs_torch(x_mesh * y_mesh)

    B = torch.stack(
        [
            b0,
            bx,
            by,
            bxx,
            byy,
            bxy,
        ],
        dim=1,
    )

    return x_mesh, y_mesh, B


def mesh_raw_from_coef_torch(
    coef,
    B: torch.Tensor,
    raw_cap: float = 4.0,
):
    """
    Generate bounded raw values for all final meshes.

    coef:
        Coefficients corresponding to the columns of B.

    raw_uncapped:
        B @ coef

    raw_mesh:
        Smoothly limited to (-raw_cap, raw_cap).
    """
    coef = torch.as_tensor(
        coef,
        device=B.device,
        dtype=B.dtype,
    )

    raw_uncapped = B @ coef

    # Smoothly limit each mesh value to (-raw_cap, raw_cap)
    raw_mesh = raw_cap * torch.tanh(raw_uncapped / raw_cap)

    return raw_mesh


def smooth_raw_cap_torch(
    raw_uncapped: torch.Tensor,
    raw_cap: float,
) -> torch.Tensor:
    """
    Smoothly limit raw values to (-raw_cap, raw_cap).

    raw_uncapped = 0       -> raw = 0
    raw_uncapped -> ±inf   -> raw -> ±raw_cap
    """
    return raw_cap * torch.tanh(raw_uncapped / raw_cap)
