import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import List, Tuple
from helpers import point_in_convex_polygon_xy, compute_eta_prob_from_J


@dataclass
class Rays(nn.Module):
    pos: torch.Tensor     # (N,3) float
    dir: torch.Tensor     # (N,3) float unit
    E: torch.Tensor       # (N,2) complex
    ray_id: torch.Tensor  # (N,) long (FOV sampling number)
    lmd_id: torch.Tensor  # (N,) long
    state: torch.Tensor   # (N,) long (0 or 1)
    eff: torch.Tensor     # (N,) long

    def to(self, device):
        self.pos = self.pos.to(device)
        self.dir = self.dir.to(device)
        self.E = self.E.to(device)
        self.ray_id = self.ray_id.to(device)
        self.lmd_id = self.lmd_id.to(device)
        self.state = self.state.to(device)
        self.eff = self.eff.to(device)
        return self

    def __len__(self):
        return self.pos.shape[0]
    
    def clone(self):
        return Rays(
            pos=self.pos.clone(),
            dir=self.dir.clone(),
            E=self.E.clone(),
            eff=self.eff.clone(),
            state=self.state.clone(),
            lmd_id=self.lmd_id.clone(),
            ray_id=self.ray_id.clone(),
        )


@dataclass
class RectWaveguide:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    t: float

    def inside_xy(self, pos: torch.Tensor) -> torch.Tensor:
        x, y = pos[:, 0], pos[:, 1]
        return (x >= self.x_min) & (x <= self.x_max) & (y >= self.y_min) & (y <= self.y_max)

    def intersect_plane_z(self, rays: Rays, z_plane: float) -> torch.Tensor:
        dz = rays.dir[:, 2]
        num = z_plane - rays.pos[:, 2]
        t_hit = num / dz
        invalid = (dz.abs() < 1e-12) | (t_hit <= 1e-6)
        return torch.where(invalid, torch.full_like(t_hit, float("inf")), t_hit)

    def next_surface(self, rays: Rays) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dz = rays.dir[:, 2]
        z  = rays.pos[:, 2]

        going_top = dz > 0
        z_target = torch.where(
            going_top,
            torch.full_like(z, self.t),
            torch.zeros_like(z)
        )

        t_hit = (z_target - z) / dz

        hit_pos = rays.pos + t_hit[:, None] * rays.dir

        surface = torch.where(
            going_top,
            torch.ones_like(dz, dtype=torch.long),
            torch.zeros_like(dz, dtype=torch.long)
        )

        return surface, t_hit, hit_pos


class GratingRegion(nn.Module):
    def __init__(self, polygon_xy, K_vec_xy, phi_vec_xy):
        super().__init__()
        self.register_buffer('polygon_xy', polygon_xy) 
        self.register_buffer('K_vec_xy', K_vec_xy)
        self.phi_vec_xy = phi_vec_xy

        x_min, y_min = polygon_xy.min(dim=0)[0]
        x_max, y_max = polygon_xy.max(dim=0)[0]
        self.register_buffer('bbox', torch.stack([x_min, y_min, x_max, y_max]))
    
    def is_in_bbox(self, xy: torch.Tensor) -> torch.Tensor:
        return (xy[:, 0] >= self.bbox[0]) & (xy[:, 0] <= self.bbox[2]) & \
               (xy[:, 1] >= self.bbox[1]) & (xy[:, 1] <= self.bbox[3])


class TopSurfacePartition(nn.Module):
    def __init__(self, regions: List[GratingRegion]):
        super().__init__()
        self.regions = nn.ModuleList(regions)

    # def classify(self, hit_pos: torch.Tensor, batch_size: int = 100000) -> torch.Tensor:
    #     xy = hit_pos[:, :2]
    #     N = xy.shape[0]
    #     region_idx = torch.full((N,), -1, device=xy.device, dtype=torch.long)

    #     for start_idx in range(0, N, batch_size):
    #         end_idx = min(start_idx + batch_size, N)
    #         xy_batch = xy[start_idx:end_idx]
            
    #         for i, reg in enumerate(self.regions):
    #             with torch.no_grad():
    #                 inside = point_in_convex_polygon_xy(xy_batch, reg.polygon_xy)

    #             mask = (region_idx[start_idx:end_idx] < 0) & inside
    #             region_idx[start_idx:end_idx][mask] = i
                
    #     return region_idx
    
    def classify(self, hit_pos: torch.Tensor, batch_size: int = 100000) -> torch.Tensor:
        xy = hit_pos[:, :2]
        N = xy.shape[0]
        device = xy.device
        region_idx = torch.full((N,), -1, device=device, dtype=torch.long)

        with torch.no_grad():
            for i, reg in enumerate(self.regions):
                potential_mask = (region_idx < 0) & reg.is_in_bbox(xy)
                if not potential_mask.any():
                    continue
                potential_indices = torch.where(potential_mask)[0]
                potential_xy = xy[potential_indices]

                num_potential = potential_indices.shape[0]
                for start in range(0, num_potential, batch_size):
                    end = min(start + batch_size, num_potential)

                    batch_xy = potential_xy[start:end]
                    batch_indices = potential_indices[start:end]

                    inside_precise = point_in_convex_polygon_xy(batch_xy, reg.polygon_xy)

                    if inside_precise.any():
                        region_idx[batch_indices[inside_precise]] = i
                        
        return region_idx


class LUTModel_slant(nn.Module):
    def __init__(self,
                 partition, rcwa_model, 
                 lam_vec, n_wg, n_ridge, Lx,
                 th_in_ic, phi_in_ic, 
                 th_out_ic, phi_out_ic, 
                 th_out_ic2, phi_out_ic2,
                 th_out_fc, phi_out_fc,
                 th_out_oc, phi_out_oc,
                 num_fc, num_oc):

        super().__init__()

        self.partition = partition
        self.rcwa_model = rcwa_model

        self.lam_vec = lam_vec
        self.Lx = Lx

        self.th_in_ic = th_in_ic
        self.phi_in_ic = phi_in_ic
        self.th_out_ic = th_out_ic
        self.phi_out_ic = phi_out_ic
        self.th_out_ic2 = th_out_ic2
        self.phi_out_ic2 = phi_out_ic2 
        self.th_out_fc = th_out_fc
        self.phi_out_fc = phi_out_fc
        self.th_out_oc = th_out_oc
        self.phi_out_oc = phi_out_oc

        self.num_fc = num_fc
        self.num_oc = num_oc

        self.n_wg = n_wg
        self.n_ridge = n_ridge
    
    @staticmethod
    def assemble_jones_over_lam_torch(
        lam0: torch.Tensor,
        theta_list: torch.Tensor,
        phi_list: torch.Tensor,
        n1, n2,
        Lx: torch.Tensor,
        n_groove, n_ridge,
        fill_factor: torch.Tensor,
        slant_angle: torch.Tensor,
        d_total: torch.Tensor,
        rcwa,
        valid_idx: torch.Tensor,
        dtype: torch.dtype = torch.complex64
    ):
        # infer device from inputs (safer than passing a string)
        device = lam0.device
        lam0 = lam0.to(device=device)
        theta_list = theta_list.to(device=device)
        phi_list = phi_list.to(device=device)

        Nlam = lam0.numel()

        rt_mask = torch.zeros((2, 5), device=device, dtype=dtype)
        r_idx = valid_idx[(valid_idx >= 0) & (valid_idx <= 4)]
        if r_idx.numel() > 0:
            rt_mask[0, r_idx] = 1.0
        t_idx = valid_idx[(valid_idx >= 5) & (valid_idx <= 9)] - 5
        if t_idx.numel() > 0:
            rt_mask[1, t_idx] = 1.0

        J_per_lam = []  # will hold (Nangle, 2, M, 2, 2) for each k

        E1 = torch.tensor(1+0j, device=device, dtype=dtype)
        E0 = torch.tensor(0+0j, device=device, dtype=dtype)

        for k in range(Nlam):
            lam_k = lam0[k]  # tensor scalar

            # --- TE incidence ---
            a_ref, b_ref, a_trn, b_trn = rcwa(
                Lx=Lx, lam0=lam_k,
                theta=theta_list[k],
                phi=phi_list[k],
                te=E1,
                tm=E0,
                n1=n1, n2=n2, n_groove=n_groove, n_ridge=n_ridge, 
                fill_factor=fill_factor, 
                slant_angle=slant_angle, d_total=d_total
            ) 

            # --- TM incidence ---
            c_ref, d_ref, c_trn, d_trn = rcwa(
                Lx=Lx, lam0=lam_k,
                theta=theta_list[k],
                phi=phi_list[k],
                te=E0,
                tm=E1,
                n1=n1, n2=n2, n_groove=n_groove, n_ridge=n_ridge, 
                fill_factor=fill_factor, 
                slant_angle=slant_angle, d_total=d_total
            )

            num_orders = a_ref.shape[-1]
            center = num_orders // 2
            
            a_ref = a_ref[:, center-2:center+3]
            b_ref = b_ref[:, center-2:center+3]
            a_trn = a_trn[:, center-2:center+3]
            b_trn = b_trn[:, center-2:center+3]

            c_ref = c_ref[:, center-2:center+3]
            d_ref = d_ref[:, center-2:center+3]
            c_trn = c_trn[:, center-2:center+3]
            d_trn = d_trn[:, center-2:center+3]

            # ensure complex dtype
            a_ref = a_ref.to(dtype); b_ref = b_ref.to(dtype)
            c_ref = c_ref.to(dtype); d_ref = d_ref.to(dtype)
            a_trn = a_trn.to(dtype); b_trn = b_trn.to(dtype)
            c_trn = c_trn.to(dtype); d_trn = d_trn.to(dtype)

            # (Nangle, M, 2, 2)
            J_ref = torch.stack(
                (torch.stack((a_ref, c_ref), dim=-1),
                torch.stack((b_ref, d_ref), dim=-1)),
                dim=-2
            )
            J_trn = torch.stack(
                (torch.stack((a_trn, c_trn), dim=-1),
                torch.stack((b_trn, d_trn), dim=-1)),
                dim=-2
            )

            # (Nangle, 2, M, 2, 2)   where dim=1 is [R, T]
            J_k = torch.stack((J_ref, J_trn), dim=1)
            J_k = J_k * rt_mask.view(1, 2, 5, 1, 1).to(dtype)
            J_per_lam.append(J_k)

        # (Nlam, Nangle, 2, M, 2, 2)
        J_out = torch.stack(J_per_lam, dim=0)
        return J_out
    
    def forward(self, 
            slant_ic, thick_ic, ff_ic,
            slant_fc, thick_fc, ff_fc,
            slant_oc, thick_oc, ff_oc):
        device = slant_ic.device

        # Generating in-coupling LUT for IC region
        reg = self.partition.regions[0]
        phi_vec_xy=reg.phi_vec_xy
        valid_idx = torch.tensor([6, 8], device=device) 
        J_inital = self.assemble_jones_over_lam_torch(
            self.lam_vec, self.th_in_ic, self.phi_in_ic-phi_vec_xy,
            1.0, self.n_wg, self.Lx[0], 1.0, self.n_ridge, ff_ic, slant_ic, thick_ic,
            self.rcwa_model, valid_idx
        )

        # Generating LUTs for the following grating interactions (within waveguide)
        J_tables = []
        valid_idx = torch.tensor([2, 4], device=device) 
        J00 = self.assemble_jones_over_lam_torch(
            self.lam_vec, self.th_out_ic2, self.phi_out_ic2-phi_vec_xy,
            self.n_wg, 1.0, self.Lx[0], 1.0, self.n_ridge, ff_ic, -slant_ic, thick_ic,
            self.rcwa_model, valid_idx
        )
        valid_idx = torch.tensor([0, 2], device=device)
        J01 = self.assemble_jones_over_lam_torch(
            self.lam_vec, self.th_out_ic,  self.phi_out_ic-phi_vec_xy,
            self.n_wg, 1.0, self.Lx[0], 1.0, self.n_ridge, ff_ic, -slant_ic, thick_ic,
            self.rcwa_model, valid_idx
        )
        J_eye = torch.zeros_like(J00).to(dtype=torch.complex64)
        eye_2x2 = torch.eye(2, dtype=J00.dtype, device=J00.device)
        J_eye[:, :, 0, 2, :, :] = eye_2x2
        J_tables.append(torch.stack([J00, J01, J_eye, J_eye], dim=0))
        
        reg = self.partition.regions[1]
        phi_vec_xy=reg.phi_vec_xy
        for kk in range(self.num_fc):
            valid_idx = torch.tensor([2, 3], device=device)
            Jk1 = self.assemble_jones_over_lam_torch(
                self.lam_vec, self.th_out_ic, self.phi_out_ic-phi_vec_xy,
                self.n_wg, 1.0, self.Lx[1], 1.0, self.n_ridge, ff_fc[kk], -slant_fc[kk], thick_fc[kk],
                self.rcwa_model, valid_idx
            )
            valid_idx = torch.tensor([1, 2], device=device)
            Jk2 = self.assemble_jones_over_lam_torch(
                self.lam_vec, self.th_out_fc, self.phi_out_fc-phi_vec_xy,
                self.n_wg, 1.0, self.Lx[1], 1.0, self.n_ridge, ff_fc[kk], -slant_fc[kk], thick_fc[kk],
                self.rcwa_model, valid_idx
            )
            J_tables.append(torch.stack([J_eye, Jk1, Jk2, torch.zeros_like(J00).to(dtype=torch.complex64)], dim=0))
        
        reg = self.partition.regions[1+self.num_fc]
        phi_vec_xy=reg.phi_vec_xy
        for kk in range(self.num_oc):
            valid_idx = torch.tensor([2, 4, 8], device=device)
            Jk2 = self.assemble_jones_over_lam_torch(
                self.lam_vec, self.th_out_fc, self.phi_out_fc-phi_vec_xy,
                self.n_wg, 1.0, self.Lx[2], 1.0, self.n_ridge, ff_oc[kk], -slant_oc[kk], thick_oc[kk],
                self.rcwa_model, valid_idx
            )
            valid_idx = torch.tensor([0, 2, 6], device=device)
            Jk3 = self.assemble_jones_over_lam_torch(
                self.lam_vec, self.th_out_oc, self.phi_out_oc-phi_vec_xy,
                self.n_wg, 1.0, self.Lx[2], 1.0, self.n_ridge, ff_oc[kk], -slant_oc[kk], thick_oc[kk],
                self.rcwa_model, valid_idx
            )
            J_tables.append(torch.stack([J_eye, J_eye, Jk2, Jk3], dim=0))
        J_tables = torch.stack(J_tables, dim=0)

        return J_inital, J_tables


class Simulator_nLUT_record(nn.Module):
    def __init__(self, 
                 wg, partition, 
                 th_in_ic, 
                 lam_vec, orders, n_wg, n_ridge, 
                 num_fc, num_oc, H, W, eye_relief,
                 eb_x0, eb_x1, eb_y0, eb_y1):
        super().__init__()

        self.wg = wg
        self.partition = partition

        self.lam_vec = lam_vec
        self.orders = orders

        self.th_in_ic = th_in_ic

        self.n_wg = n_wg
        self.n_ridge = n_ridge
        self.num_fc = num_fc
        self.num_oc = num_oc
        self.H = int(H)
        self.W = int(W)
        self.eye_relief = eye_relief
        self.eb_x0 = eb_x0
        self.eb_x1 = eb_x1
        self.eb_y0 = eb_y0
        self.eb_y1 = eb_y1

    @staticmethod
    def apply_TIR_phase_to_tm(E: torch.Tensor, dir_vec: torch.Tensor, n_wg: float) -> torch.Tensor:
        # cos(theta) for incidence on z-plane
        cos_th = dir_vec[:, 2].abs()
        sin2_th = (1.0 - cos_th**2)
        sin_th = torch.sqrt(sin2_th)

        # sqrt_term = sqrt(n^2 sin^2 th - 1)
        sqrt_arg = (n_wg**2) * (sin_th**2) - 1.0
        sqrt_term = torch.sqrt(sqrt_arg)

        # phi1, phi2
        phi1 = 2.0 * torch.atan(sqrt_term / (n_wg * cos_th))
        phi2 = 2.0 * torch.atan((n_wg * sqrt_term) / cos_th)

        dphi = (phi1 - phi2).to(E.dtype)

        phase = torch.exp(1j * dphi)

        E0 = E[:, 0]
        E1 = E[:, 1] * phase
        E_new = torch.stack([E0, E1], dim=1)
        return E_new
    
    @staticmethod
    def intersect_eyebox_plane(pos, dir, z_eye, x0, x1, y0, y1, eps=1e-12):
        dz = dir[:, 2]
        # need rays going upward to reach plane
        valid_dir = dz > eps

        t = (z_eye - pos[:, 2]) / dz.clamp_min(eps)
        valid_t = t > eps

        hit = pos + t[:, None] * dir
        inside = (hit[:, 0] >= x0) & (hit[:, 0] <= x1) & (hit[:, 1] >= y0) & (hit[:, 1] <= y1)

        hit_mask = valid_dir & valid_t & inside
        hit_xy = hit[:, :2]

        return hit_mask, hit_xy
    
    @staticmethod
    def splat_to_eyebox(self, eyebox, hit_xy, hit_eff, hit_lmd, hit_fov):
        dtype = hit_xy.dtype

        # Map physical coordinates to continuous pixel coordinates
        px = (hit_xy[:, 0] - self.eb_x0) / (self.eb_x1 - self.eb_x0) * (self.W - 1)
        py = (hit_xy[:, 1] - self.eb_y0) / (self.eb_y1 - self.eb_y0) * (self.H - 1)

        # Neighbor pixel indices
        x0 = torch.floor(px).long()
        y0 = torch.floor(py).long()
        x1 = (x0 + 1).clamp(max=self.W - 1)
        y1 = (y0 + 1).clamp(max=self.H - 1)

        # Fractional offsets
        dx = px - x0.to(dtype)
        dy = py - y0.to(dtype)

        # Bilinear weights
        w00 = (1.0 - dx) * (1.0 - dy)
        w10 = dx * (1.0 - dy)
        w01 = (1.0 - dx) * dy
        w11 = dx * dy

        # Accumulate to 4 neighboring pixels
        eyebox.index_put_((hit_lmd, hit_fov, y0, x0), hit_eff * w00, accumulate=True)
        eyebox.index_put_((hit_lmd, hit_fov, y0, x1), hit_eff * w10, accumulate=True)
        eyebox.index_put_((hit_lmd, hit_fov, y1, x0), hit_eff * w01, accumulate=True)
        eyebox.index_put_((hit_lmd, hit_fov, y1, x1), hit_eff * w11, accumulate=True)

        return eyebox
   
    def forward_record2(self, rays: Rays,
            J_initial: torch.Tensor, J_tables: torch.Tensor,
            num_bounces: int = 1000):
        
        device = rays.pos.device
        
        Nang = self.th_in_ic.shape[1]
        num_wl = self.lam_vec.shape[0]
        Nrays = rays.pos.shape[0]

        # Initialize eyebox matrix
        eyebox = torch.zeros(
            (num_wl, Nang, self.H, self.W),
            device=device,
            dtype=torch.float64
        )

        # recording
        sel_history = []
        eyebox_ray_idx_list = []

        # In-coupling for all rays
        J_all = J_initial[rays.lmd_id, rays.ray_id]
        reg = self.partition.regions[0]  # IC region
        dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
            m_vals=self.orders,              # (M,)
            J_all=J_all,                 # (N,2,5,2,2)
            E_in=rays.E,             # (N,2)
            dir_in=rays.dir,         # (N,3)
            K_xy=reg.K_vec_xy,            # (2,)
            lam=self.lam_vec[rays.lmd_id],  # (N,)
            n_in=1.0,
            n_out_T=self.n_wg,
        )

        sel = torch.multinomial(p, 1).squeeze(-1)
        batch_idx = torch.arange(Nrays, device=device)

        # record initial sel
        sel_history.append((
            batch_idx.detach().cpu(),
            sel.detach().to(torch.int8).cpu()
        ))

        E_out = E_all[batch_idx, sel]
        norm = torch.sqrt((E_out.abs()**2).sum(dim=-1))  # (Nr,)
        rays.E = E_out / norm.unsqueeze(-1)
        rays.eff = rays.eff * (eta[batch_idx, sel] / p[batch_idx, sel].detach())
        rays.dir = dir_all[batch_idx, sel]
        flip = (sel != 6)
        rays.state = rays.state ^ flip.long()
        
        # Main ray tracing loop
        for _ in range(num_bounces):
            surface, t_hit, hit_pos = self.wg.next_surface(rays)

            inside = self.wg.inside_xy(hit_pos)
            alive = inside & torch.isfinite(t_hit) & (rays.eff > 0.0)
            if alive.sum() <= 10:
                break

            rays.pos = hit_pos

            # bottom: TIR with phase update
            bottom = alive & (surface == 0)
            if bottom.any():
                # print(f"Bounce {ii+1}: {bottom.sum()} rays hit bottom surface")
                bi = torch.where(bottom)[0]
                rays.E[bi] = self.apply_TIR_phase_to_tm(rays.E[bi], rays.dir[bi], n_wg=self.n_wg)
                rays.dir[bi, 2] *= -1.0

            # top: region classification
            top = alive & (surface == 1)
            if top.any():
                # print(f"Bounce {ii+1}: {top.sum()} rays hit top surface")
                ti = torch.where(top)[0]
                region_idx = self.partition.classify(rays.pos[ti])

                # bare glass on top: TIR with phase update
                bare = region_idx < 0
                if bare.any():
                    bi = ti[bare]
                    rays.E[bi] = self.apply_TIR_phase_to_tm(rays.E[bi], rays.dir[bi], n_wg=self.n_wg)
                    rays.dir[bi, 2] *= -1.0

                # grating regions: LUT lookup, sampling, update
                gr = region_idx >= 0
                if gr.any():
                    gi = ti[gr]
                    ridx = region_idx[gr]

                    # group by region for LUT access
                    for r_i in torch.unique(ridx):
                        mask = (ridx == r_i)
                        gii = gi[mask]  # indices into rays

                        reg = self.partition.regions[int(r_i)]
                        J_LUT = J_tables[int(r_i)]               # (state,lmd_id,ray_id,RT,M,2,2)

                        # fetch all orders Jones for each ray in this region
                        # (Nr,M,2,2)
                        J_all = J_LUT[rays.state[gii], rays.lmd_id[gii], rays.ray_id[gii]]

                        # compute eta/p from Jones + current polarization
                        dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
                            m_vals=self.orders,              # (M,)
                            J_all=J_all,                 # (N,2,5,2,2)
                            E_in=rays.E[gii],             # (N,2)
                            dir_in=rays.dir[gii],         # (N,3)
                            K_xy=reg.K_vec_xy,            # (2,)
                            lam=self.lam_vec[rays.lmd_id[gii]],  # (N,)
                            n_in=self.n_wg,               # case A: incident in waveguide
                            n_out_T=1.0,                  # transmit to air
                        )

                        # sample order idx
                        sel = torch.multinomial(p, 1).squeeze(-1)
                        event_idx = sel // 5

                        # record sel
                        sel_history.append((
                            gii.detach().cpu(),
                            sel.detach().to(torch.int8).cpu()
                        ))

                        local_idx = torch.arange(gii.numel(), device=device)

                        # selected polarization update
                        E_out = E_all[local_idx, sel]
                        norm = torch.sqrt((E_out.abs()**2).sum(dim=-1))
                        rays.E[gii] = E_out / norm.unsqueeze(-1)
                        rays.eff[gii] = rays.eff[gii] * (eta[local_idx, sel] / p[local_idx, sel].detach())
                        rays.dir[gii] = dir_all[local_idx, sel]

                        # update state with selected order index (or order value)
                        m_sel = sel % 5
                        change = (m_sel >= 3).long() - (m_sel <= 1).long()
                        rays.state[gii] = ((rays.state[gii] + change) % 4).long()

                        # accumulate to eyebox if out-coupler
                        out_mask = (event_idx == 1)
                        if out_mask.any():
                            out_idx = gii[out_mask]          # indices in rays
                            out_pos = rays.pos[out_idx]      # (No,3) on top surface
                            out_dir = rays.dir[out_idx]      # (No,3) updated by grating equation
                            out_lmd = rays.lmd_id[out_idx]   # (No,)
                            out_fov = rays.ray_id[out_idx]   # (No,)
                            out_eff = rays.eff[out_idx]      # (No,)

                            # Intersect with eyebox plane+rectangle
                            hit_mask, hit_xy = self.intersect_eyebox_plane(
                                out_pos, out_dir,
                                z_eye=self.eye_relief,
                                x0=self.eb_x0, x1=self.eb_x1,
                                y0=self.eb_y0, y1=self.eb_y1
                            )
                            
                            if hit_mask.any():
                                hit_ray_idx = out_idx[hit_mask]
                                eyebox_ray_idx_list.append(hit_ray_idx.detach().cpu())

                                eyebox = self.splat_to_eyebox(
                                    self=self,
                                    eyebox=eyebox,
                                    hit_xy=hit_xy[hit_mask].detach(),
                                    hit_eff=out_eff[hit_mask],
                                    hit_lmd=out_lmd[hit_mask],
                                    hit_fov=out_fov[hit_mask]
                                )
                            
                            rays.eff[out_idx] = 0.0

        eyebox_ray_idx = torch.cat(eyebox_ray_idx_list, dim=0)
        eyebox_ray_idx = torch.unique(eyebox_ray_idx, sorted=True)

        n_hit = eyebox_ray_idx.numel()
        ray_to_row = {int(r.item()): i for i, r in enumerate(eyebox_ray_idx)}
        eyebox_sel_list = [[] for _ in range(n_hit)]
        for idx_step, sel_step in sel_history:
            idx_list = idx_step.tolist()
            sel_list = sel_step.tolist()

            for r, s in zip(idx_list, sel_list):
                row = ray_to_row.get(r, None)
                if row is not None:
                    eyebox_sel_list[row].append(int(s))

        return eyebox, eyebox_ray_idx, eyebox_sel_list

    def forward_record(
        self,
        rays: Rays,
        J_initial: torch.Tensor,
        J_tables: torch.Tensor,
        num_bounces: int = 1000,
    ):
        device = rays.pos.device
        Nrays = rays.pos.shape[0]

        # ------------------------------------------------------------
        # sel_record:
        #   shape = (num_bounces + 1, Nrays)
        #
        # row 0:
        #   IC selection
        #
        # row bounce_id + 1:
        #   selected sel when that ray encounters a grating during
        #   this bounce
        #
        # -1 means this ray does not interact with a grating at that
        # bounce.
        # ------------------------------------------------------------
        PATH_SENTINEL = -1

        sel_record = torch.full(
            (num_bounces + 1, Nrays),
            PATH_SENTINEL,
            dtype=torch.int8,
            device=device,
        )

        # Store only global ray indices that finally out-couple and
        # physically intersect the eyebox.
        eyebox_ray_idx_list = []

        # ============================================================
        # 1. Initial in-coupling
        # ============================================================
        J_all = J_initial[rays.lmd_id, rays.ray_id]

        reg = self.partition.regions[0]  # IC region

        dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
            m_vals=self.orders,
            J_all=J_all,
            E_in=rays.E,
            dir_in=rays.dir,
            K_xy=reg.K_vec_xy,
            lam=self.lam_vec[rays.lmd_id],
            n_in=1.0,
            n_out_T=self.n_wg,
        )

        sel = torch.multinomial(p, 1).squeeze(-1)
        batch_idx = torch.arange(Nrays, device=device)

        # Record IC selection.
        sel_record[0, batch_idx] = sel.to(torch.int8)

        E_out = E_all[batch_idx, sel]
        norm = torch.sqrt((E_out.abs() ** 2).sum(dim=-1))

        rays.E = E_out / norm.unsqueeze(-1)

        rays.eff = rays.eff * (
            eta[batch_idx, sel] / p[batch_idx, sel].detach()
        )

        rays.dir = dir_all[batch_idx, sel]

        # Keep your original IC state update rule.
        flip = (sel != 6)
        rays.state = rays.state ^ flip.long()

        # ============================================================
        # 2. Main ray tracing loop
        # ============================================================
        for bounce_id in range(num_bounces):

            surface, t_hit, hit_pos = self.wg.next_surface(rays)

            inside = self.wg.inside_xy(hit_pos)

            alive = (
                inside
                & torch.isfinite(t_hit)
                & (rays.eff > 0.0)
            )

            if alive.sum() <= 10:
                break

            rays.pos = hit_pos

            # --------------------------------------------------------
            # Bottom surface: TIR
            # --------------------------------------------------------
            bottom = alive & (surface == 0)

            if bottom.any():
                bi = torch.where(bottom)[0]

                rays.E[bi] = self.apply_TIR_phase_to_tm(
                    rays.E[bi],
                    rays.dir[bi],
                    n_wg=self.n_wg,
                )

                rays.dir[bi, 2] *= -1.0

            # --------------------------------------------------------
            # Top surface
            # --------------------------------------------------------
            top = alive & (surface == 1)

            if not top.any():
                continue

            ti = torch.where(top)[0]

            region_idx = self.partition.classify(rays.pos[ti])

            # --------------------------------------------------------
            # Bare glass on top: TIR
            # --------------------------------------------------------
            bare = region_idx < 0

            if bare.any():
                bi = ti[bare]

                rays.E[bi] = self.apply_TIR_phase_to_tm(
                    rays.E[bi],
                    rays.dir[bi],
                    n_wg=self.n_wg,
                )

                rays.dir[bi, 2] *= -1.0

            # --------------------------------------------------------
            # Grating regions
            # --------------------------------------------------------
            gr = region_idx >= 0

            if not gr.any():
                continue

            gi = ti[gr]
            ridx = region_idx[gr]

            for r_i in torch.unique(ridx):

                mask = (ridx == r_i)
                gii = gi[mask]

                reg = self.partition.regions[int(r_i)]
                J_LUT = J_tables[int(r_i)]

                J_all = J_LUT[
                    rays.state[gii],
                    rays.lmd_id[gii],
                    rays.ray_id[gii],
                ]

                dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
                    m_vals=self.orders,
                    J_all=J_all,
                    E_in=rays.E[gii],
                    dir_in=rays.dir[gii],
                    K_xy=reg.K_vec_xy,
                    lam=self.lam_vec[rays.lmd_id[gii]],
                    n_in=self.n_wg,
                    n_out_T=1.0,
                )

                # ----------------------------------------------------
                # Sample selected grating event
                # ----------------------------------------------------
                sel = torch.multinomial(p, 1).squeeze(-1)

                # Each ray can encounter only one top grating per bounce,
                # so this is safe without collision.
                sel_record[bounce_id + 1, gii] = sel.to(torch.int8)

                local_idx = torch.arange(
                    gii.numel(),
                    device=device,
                )

                # ----------------------------------------------------
                # Update polarization, efficiency, direction
                # ----------------------------------------------------
                E_out = E_all[local_idx, sel]
                norm = torch.sqrt((E_out.abs() ** 2).sum(dim=-1))

                rays.E[gii] = E_out / norm.unsqueeze(-1)

                rays.eff[gii] = rays.eff[gii] * (
                    eta[local_idx, sel] / p[local_idx, sel].detach()
                )

                rays.dir[gii] = dir_all[local_idx, sel]

                # ----------------------------------------------------
                # Update propagation state
                # ----------------------------------------------------
                event_idx = sel // 5
                m_sel = sel % 5

                change = (
                    (m_sel >= 3).long()
                    - (m_sel <= 1).long()
                )

                rays.state[gii] = (
                    (rays.state[gii] + change) % 4
                ).long()

                # ----------------------------------------------------
                # Out-coupling event
                # ----------------------------------------------------
                out_mask = (event_idx == 1)

                if not out_mask.any():
                    continue

                out_idx = gii[out_mask]

                out_pos = rays.pos[out_idx]
                out_dir = rays.dir[out_idx]

                hit_mask, _ = self.intersect_eyebox_plane(
                    out_pos,
                    out_dir,
                    z_eye=self.eye_relief,
                    x0=self.eb_x0,
                    x1=self.eb_x1,
                    y0=self.eb_y0,
                    y1=self.eb_y1,
                )

                # Record only rays that physically enter the eyebox.
                if hit_mask.any():
                    hit_ray_idx = out_idx[hit_mask]
                    eyebox_ray_idx_list.append(hit_ray_idx.detach())

                # All out-coupled rays leave the waveguide permanently.
                rays.eff[out_idx] = 0.0

        # ============================================================
        # 3. Extract paths of rays entering eyebox
        # ============================================================

        # Global ray IDs of successful rays.
        eyebox_ray_idx = torch.cat(
            eyebox_ray_idx_list,
            dim=0,
        )

        eyebox_ray_idx = torch.unique(
            eyebox_ray_idx,
            sorted=True,
        )

        # Initial size:
        #   (n_hit, num_bounces + 1)
        #
        # It stays on GPU.
        hit_path_table = sel_record[:, eyebox_ray_idx].transpose(0, 1)

        # Find the latest bounce at which at least one successful ray
        # experienced a grating interaction.
        valid_step_mask = (hit_path_table >= 0).any(dim=0)

        last_valid_step = torch.where(
            valid_step_mask
        )[0].max()

        # Keep the final valid interaction column.
        hit_path_table = hit_path_table[:, :last_valid_step + 1]

        # Actual count of grating interactions for each successful ray.
        path_len = (hit_path_table >= 0).sum(dim=1)

        # All outputs remain on GPU:
        #
        # eyebox_ray_idx: (n_hit,)
        # hit_path_table: (n_hit, last_valid_step + 1)
        # path_len:       (n_hit,)
        return eyebox_ray_idx, hit_path_table, path_len
    
    def forward2(self, rays: Rays,
            sel_list,
            J_initial: torch.Tensor, J_tables: torch.Tensor,
            num_bounces: int = 1000) -> torch.Tensor:
        
        device = rays.pos.device
        
        Nang = self.th_in_ic.shape[1]
        num_wl = self.lam_vec.shape[0]
        Nrays = rays.pos.shape[0]

        # Initialize eyebox matrix
        eyebox = torch.zeros(
            (num_wl, Nang, self.H, self.W),
            device=device,
            dtype=torch.float64
        )

        # pointer for each ray: which column of sel to use next
        sel_ptr = [0] * Nrays

        # In-coupling for all rays
        J_all = J_initial[rays.lmd_id, rays.ray_id]
        reg = self.partition.regions[0]  # IC region
        dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
            m_vals=self.orders,              # (M,)
            J_all=J_all,                 # (N,2,5,2,2)
            E_in=rays.E,             # (N,2)
            dir_in=rays.dir,         # (N,3)
            K_xy=reg.K_vec_xy,            # (2,)
            lam=self.lam_vec[rays.lmd_id],  # (N,)
            n_in=1.0,
            n_out_T=self.n_wg,
        )

        batch_idx = torch.arange(Nrays, device=device)
        sel0_list = []
        for i in range(Nrays):
            sel0_list.append(sel_list[i][sel_ptr[i]])
            sel_ptr[i] += 1
        sel0 = torch.tensor(sel0_list, dtype=torch.long, device=device)

        N = E_all.shape[0] 
        batch_idx = torch.arange(N, device=device)
        E_out = E_all[batch_idx, sel0]
        norm = torch.sqrt((E_out.abs()**2).sum(dim=-1))  # (Nr,)
        rays.E = E_out / norm.unsqueeze(-1)
        rays.eff = rays.eff * (eta[batch_idx, sel0] / p[batch_idx, sel0].detach())
        rays.dir = dir_all[batch_idx, sel0]
        flip = (sel0 != 6)
        rays.state = rays.state ^ flip.long()
        
        # Main ray tracing loop
        for _ in range(num_bounces):
            surface, t_hit, hit_pos = self.wg.next_surface(rays)

            inside = self.wg.inside_xy(hit_pos)
            alive = inside & torch.isfinite(t_hit) & (rays.eff > 0.0)
            if alive.sum() <= 10:
                break

            rays.pos = hit_pos

            # bottom: TIR with phase update
            bottom = alive & (surface == 0)
            if bottom.any():
                # print(f"Bounce {ii+1}: {bottom.sum()} rays hit bottom surface")
                bi = torch.where(bottom)[0]
                rays.E[bi] = self.apply_TIR_phase_to_tm(rays.E[bi], rays.dir[bi], n_wg=self.n_wg)
                rays.dir[bi, 2] *= -1.0

            # top: region classification
            top = alive & (surface == 1)
            if top.any():
                # print(f"Bounce {ii+1}: {top.sum()} rays hit top surface")
                ti = torch.where(top)[0]
                region_idx = self.partition.classify(rays.pos[ti])

                # bare glass on top: TIR with phase update
                bare = region_idx < 0
                if bare.any():
                    bi = ti[bare]
                    rays.E[bi] = self.apply_TIR_phase_to_tm(rays.E[bi], rays.dir[bi], n_wg=self.n_wg)
                    rays.dir[bi, 2] *= -1.0

                # grating regions: LUT lookup, sampling, update
                gr = region_idx >= 0
                if gr.any():
                    gi = ti[gr]
                    ridx = region_idx[gr]

                    # group by region for LUT access
                    for r_i in torch.unique(ridx):
                        mask = (ridx == r_i)
                        gii = gi[mask]  # indices into rays

                        reg = self.partition.regions[int(r_i)]
                        J_LUT = J_tables[int(r_i)]               # (state,lmd_id,ray_id,RT,M,2,2)

                        # fetch all orders Jones for each ray in this region
                        # (Nr,M,2,2)
                        J_all = J_LUT[rays.state[gii], rays.lmd_id[gii], rays.ray_id[gii]]

                        # compute eta/p from Jones + current polarization
                        dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
                            m_vals=self.orders,              # (M,)
                            J_all=J_all,                 # (N,2,5,2,2)
                            E_in=rays.E[gii],             # (N,2)
                            dir_in=rays.dir[gii],         # (N,3)
                            K_xy=reg.K_vec_xy,            # (2,)
                            lam=self.lam_vec[rays.lmd_id[gii]],  # (N,)
                            n_in=self.n_wg,               # case A: incident in waveguide
                            n_out_T=1.0,                  # transmit to air
                        )

                        local_idx = torch.arange(gii.numel(), device=device)
                        sel_now_list = []
                        for ray_idx in gii.tolist():
                            sel_now_list.append(sel_list[ray_idx][sel_ptr[ray_idx]])
                            sel_ptr[ray_idx] += 1
                        sel_now = torch.tensor(sel_now_list, dtype=torch.long, device=device)
                        
                        event_idx = sel_now // 5

                        # selected polarization update
                        E_out = E_all[local_idx, sel_now]
                        norm = torch.sqrt((E_out.abs()**2).sum(dim=-1))
                        rays.E[gii] = E_out / norm.unsqueeze(-1)
                        rays.eff[gii] = rays.eff[gii] * (eta[local_idx, sel_now] / p[local_idx, sel_now].detach())
                        rays.dir[gii] = dir_all[local_idx, sel_now]

                        # update state with selected order index (or order value)
                        m_sel = sel_now % 5
                        change = (m_sel >= 3).long() - (m_sel <= 1).long()
                        rays.state[gii] = ((rays.state[gii] + change) % 4).long()

                        # accumulate to eyebox if out-coupler
                        out_mask = (event_idx == 1)

                        if out_mask.any():
                            out_idx = gii[out_mask]          # indices in rays
                            out_pos = rays.pos[out_idx]      # (No,3) on top surface
                            out_dir = rays.dir[out_idx]      # (No,3) updated by grating equation
                            out_lmd = rays.lmd_id[out_idx]    # (No,)
                            out_fov = rays.ray_id[out_idx]    # (No,)
                            out_eff = rays.eff[out_idx]        # (No,)

                            # Intersect with eyebox plane+rectangle
                            hit_mask, hit_xy = self.intersect_eyebox_plane(
                                out_pos, out_dir,
                                z_eye=self.eye_relief,
                                x0=self.eb_x0, x1=self.eb_x1,
                                y0=self.eb_y0, y1=self.eb_y1
                            )
                            
                            if hit_mask.any():
                                eyebox = self.splat_to_eyebox(
                                    self=self,
                                    eyebox=eyebox,
                                    hit_xy=hit_xy[hit_mask].detach(),
                                    hit_eff=out_eff[hit_mask],
                                    hit_lmd=out_lmd[hit_mask],
                                    hit_fov=out_fov[hit_mask]
                                )
                            
                            rays.eff[out_idx] = 0.0
        return eyebox

    def forward(
        self,
        rays: Rays,
        hit_path_table: torch.Tensor,
        J_initial: torch.Tensor,
        J_tables: torch.Tensor,
        num_bounces: int = 1000,
    ) -> torch.Tensor:

        device = rays.pos.device

        Nang = self.th_in_ic.shape[1]
        num_wl = self.lam_vec.shape[0]
        Nrays = rays.pos.shape[0]

        # ------------------------------------------------------------
        # hit_path_table:
        #   shape = (Nrays, n_record_steps)
        #
        # Each row corresponds directly to the same local row in rays.
        #
        # column 0:
        #   IC selection
        #
        # column bounce_id + 1:
        #   selected grating event during this bounce
        #
        # value -1:
        #   this ray does not interact with a grating in this bounce
        # ------------------------------------------------------------
        hit_path_table = hit_path_table.to(
            device=device,
            dtype=torch.int8,
        )

        if hit_path_table.shape[0] != Nrays:
            raise ValueError(
                "hit_path_table.shape[0] must equal rays.pos.shape[0]. "
                f"Got {hit_path_table.shape[0]} path rows for {Nrays} rays."
            )

        n_record_steps = hit_path_table.shape[1]

        # hit_path_table contains one IC column plus one column per bounce.
        num_replay_bounces = min(
            num_bounces,
            n_record_steps - 1,
        )

        # ------------------------------------------------------------
        # Output eyebox matrix
        # ------------------------------------------------------------
        eyebox = torch.zeros(
            (num_wl, Nang, self.H, self.W),
            device=device,
            dtype=torch.float64,
        )

        # ============================================================
        # 1. Deterministic initial in-coupling
        # ============================================================
        J_all = J_initial[
            rays.lmd_id,
            rays.ray_id,
        ]

        reg = self.partition.regions[0]  # IC region

        dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
            m_vals=self.orders,
            J_all=J_all,
            E_in=rays.E,
            dir_in=rays.dir,
            K_xy=reg.K_vec_xy,
            lam=self.lam_vec[rays.lmd_id],
            n_in=1.0,
            n_out_T=self.n_wg,
        )

        # Column 0 stores each ray's selected IC event.
        sel0 = hit_path_table[:, 0].long()

        # All collected rays should have a valid IC selection.
        if torch.any(sel0 < 0):
            raise RuntimeError(
                "Invalid IC selection found in hit_path_table[:, 0]."
            )

        batch_idx = torch.arange(
            Nrays,
            device=device,
        )

        E_out = E_all[batch_idx, sel0]
        norm = torch.sqrt((E_out.abs() ** 2).sum(dim=-1))

        rays.E = E_out / norm.unsqueeze(-1)

        rays.eff = rays.eff * (
            eta[batch_idx, sel0]
            / p[batch_idx, sel0].detach()
        )

        rays.dir = dir_all[batch_idx, sel0]

        # Same IC state update as forward_record().
        flip = (sel0 != 6)
        rays.state = rays.state ^ flip.long()

        # ============================================================
        # 2. Deterministic replay ray tracing
        # ============================================================
        for bounce_id in range(num_replay_bounces):

            surface, t_hit, hit_pos = self.wg.next_surface(rays)

            inside = self.wg.inside_xy(hit_pos)

            alive = (
                inside
                & torch.isfinite(t_hit)
                & (rays.eff > 0.0)
            )

            # Every replayed ray reaches the eyebox, so only stop when none
            # is left (stopping at <= 10 would drop the last few hit rays).
            if alive.sum() == 0:
                break

            rays.pos = hit_pos

            # --------------------------------------------------------
            # Bottom surface: TIR
            # --------------------------------------------------------
            bottom = alive & (surface == 0)

            if bottom.any():
                bi = torch.where(bottom)[0]

                rays.E[bi] = self.apply_TIR_phase_to_tm(
                    rays.E[bi],
                    rays.dir[bi],
                    n_wg=self.n_wg,
                )

                rays.dir[bi, 2] *= -1.0

            # --------------------------------------------------------
            # Top surface
            # --------------------------------------------------------
            top = alive & (surface == 1)

            if not top.any():
                continue

            ti = torch.where(top)[0]

            region_idx = self.partition.classify(
                rays.pos[ti]
            )

            # --------------------------------------------------------
            # Bare top surface: TIR
            # --------------------------------------------------------
            bare = region_idx < 0

            if bare.any():
                bi = ti[bare]

                rays.E[bi] = self.apply_TIR_phase_to_tm(
                    rays.E[bi],
                    rays.dir[bi],
                    n_wg=self.n_wg,
                )

                rays.dir[bi, 2] *= -1.0

            # --------------------------------------------------------
            # Grating regions
            # --------------------------------------------------------
            gr = region_idx >= 0

            if not gr.any():
                continue

            gi = ti[gr]
            ridx = region_idx[gr]

            # Each ray can only hit one top-side region per bounce.
            for r_i in torch.unique(ridx):

                mask = (ridx == r_i)
                gii = gi[mask]  # local row indices in rays / path table

                reg = self.partition.regions[int(r_i)]
                J_LUT = J_tables[int(r_i)]

                J_all = J_LUT[
                    rays.state[gii],
                    rays.lmd_id[gii],
                    rays.ray_id[gii],
                ]

                dir_all, p, eta, E_all, sum_eta = compute_eta_prob_from_J(
                    m_vals=self.orders,
                    J_all=J_all,
                    E_in=rays.E[gii],
                    dir_in=rays.dir[gii],
                    K_xy=reg.K_vec_xy,
                    lam=self.lam_vec[rays.lmd_id[gii]],
                    n_in=self.n_wg,
                    n_out_T=1.0,
                )

                # ----------------------------------------------------
                # Directly index the deterministic selected path.
                #
                # gii is already the local row index of rays, so it
                # directly matches the row index in hit_path_table.
                # ----------------------------------------------------
                sel_now = hit_path_table[
                    gii,
                    bounce_id + 1,
                ].long()

                # In a deterministic replay, every ray that actually
                # reaches a grating must have a recorded selection.
                if torch.any(sel_now < 0):
                    raise RuntimeError(
                        f"Missing sel record at bounce {bounce_id} "
                        "for a ray that reached a grating."
                    )

                local_idx = torch.arange(
                    gii.numel(),
                    device=device,
                )

                # ----------------------------------------------------
                # Update polarization, efficiency, and direction
                # ----------------------------------------------------
                E_out = E_all[local_idx, sel_now]
                norm = torch.sqrt((E_out.abs() ** 2).sum(dim=-1))

                rays.E[gii] = E_out / norm.unsqueeze(-1)

                rays.eff[gii] = rays.eff[gii] * (
                    eta[local_idx, sel_now]
                    / p[local_idx, sel_now].detach()
                )

                rays.dir[gii] = dir_all[local_idx, sel_now]

                # ----------------------------------------------------
                # Update propagation state
                # ----------------------------------------------------
                event_idx = sel_now // 5
                m_sel = sel_now % 5

                change = (
                    (m_sel >= 3).long()
                    - (m_sel <= 1).long()
                )

                rays.state[gii] = (
                    (rays.state[gii] + change) % 4
                ).long()

                # ----------------------------------------------------
                # Out-coupling event
                # ----------------------------------------------------
                out_mask = (event_idx == 1)

                if not out_mask.any():
                    continue

                out_idx = gii[out_mask]

                out_pos = rays.pos[out_idx]
                out_dir = rays.dir[out_idx]

                out_lmd = rays.lmd_id[out_idx]
                out_fov = rays.ray_id[out_idx]
                out_eff = rays.eff[out_idx]

                hit_mask, hit_xy = self.intersect_eyebox_plane(
                    out_pos,
                    out_dir,
                    z_eye=self.eye_relief,
                    x0=self.eb_x0,
                    x1=self.eb_x1,
                    y0=self.eb_y0,
                    y1=self.eb_y1,
                )

                if hit_mask.any():
                    eyebox = self.splat_to_eyebox(
                        self=self,
                        eyebox=eyebox,
                        hit_xy=hit_xy[hit_mask].detach(),
                        hit_eff=out_eff[hit_mask],
                        hit_lmd=out_lmd[hit_mask],
                        hit_fov=out_fov[hit_mask],
                    )

                # The selected event transmits/out-couples, so this ray
                # must stop propagating inside the waveguide.
                rays.eff[out_idx] = 0.0

        return eyebox
