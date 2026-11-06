import math
import torch
import torch.nn as nn
import numpy as np
import time
from datetime import date
import os
from dataclasses import dataclass
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
from diff_RCWA_model import SRGPermittivity, DifferentiableRCWA1D_Efield, SlantedDifferentiableRCWA1D_Efield_CKP
from waveguide_structure_gene import couplers_coor_full_color_customize_AUO_mesh
from diff_raytracing_model import Rays, RectWaveguide, GratingRegion, TopSurfacePartition, Simulator_nLUT_record, LUTModel_slant
from helpers import normalize, sample_points_in_polygon, evaluate_eyebox_cv_torch_9lam, sigmoid_range, save_ckpt, load_ckpt, collect_eyebox_rays2, inv_sigmoid_range, make_mesh_basis_torch, mesh_raw_from_coef_torch, smooth_raw_cap_torch

device="cuda"

## Define system parameters
# Horizontal & Vertical FoV (degree)
FoV_x = 17.68
FoV_y = 17.68
num_FOV_x = 18 # sampling number of FoV_x
num_FOV_y = 18 # sampling number of FoV_y

# RGB central wavelengths (nm)
lmd = np.array([457.5, 465, 472.5, 522, 532, 542, 610, 620, 630])

# Waveguide parameters
n_g = 2.0 # refractive index of waveguide
n_c = 2.6 # refractive index of grating
t = 0.7 # thickness of the waveguide (mm)

# Eyebox size & position, eye relief
x_eb = 12 # size of the eyebox (x: mm)
y_eb = 8 # size of the eyebox (y: mm)
x_eb0 = 0 # Eyebox position (coordinates) (x: mm)
y_eb0 = 15 # Eyebox position (coordinates) (y: mm)
er = -16 # eye relief (mm)

# In-coupler position (mm)
x_ic0 = -28
y_ic0 = 15

# Coupler grating period (nm) & direction (degree)
Lambda_ic = 377
phi_ic = -38
Lambda_oc = 377
phi_oc = -142

# number of folding- & out-couplers
num_FC_x = 8
num_FC_y = 6
num_OC_x = 7
num_OC_y = 5

IC, FC, FC_offset, OC, OC_offset, \
mesh_coords_fc, mesh_coords_oc, \
_, _, _, _, \
_, _, _, \
Lambda_ic, phi_ic, Lambda_fc, phi_fc, Lambda_oc, phi_oc, n_g, _, \
th_in_ic, phi_in_ic, th_out_ic, phi_out_ic, th_out_fc, phi_out_fc, \
th_out_ic2, phi_out_ic2, th_out_oc, phi_out_oc, _, \
_, _, _, _, _, _  = couplers_coor_full_color_customize_AUO_mesh(
    FoV_x, FoV_y, n_g, t, num_FC_x, num_FC_y, num_OC_x, num_OC_y, lmd,
    x_eb, y_eb, er, Lambda_ic, phi_ic, Lambda_oc, phi_oc, 
    x_ic0, y_ic0, x_eb0, y_eb0,
    num_FOV_x=num_FOV_x, num_FOV_y=num_FOV_y)

num_FC = int(len(FC_offset) - 1)
num_OC = int(len(OC_offset) - 1)

fig, ax = plt.subplots(figsize=(8, 6))
for i in range(len(OC_offset)-1):
    start = OC_offset[i]
    end = OC_offset[i+1]
    ax.fill(OC[start:end,0], OC[start:end,1], 'b', alpha=0.4, edgecolor='black')
for i in range(len(FC_offset)-1):
    start = FC_offset[i]
    end = FC_offset[i+1]
    ax.fill(FC[start:end,0], FC[start:end,1], 'g', alpha=0.4, edgecolor='black')
ax.fill(IC[:,0], IC[:,1], 'r', alpha=0.4, edgecolor='black')
ax.set_aspect('equal', adjustable='box')
ax.set_xlim(-31, 10)
ax.set_ylim(-8, 23)
ax.set_xticks(np.arange(-31, 10, 10))
ax.set_yticks(np.arange(-8, 23, 10))
ax.set_xlabel('x (mm)', fontweight='bold')
ax.set_ylabel('y (mm)', fontweight='bold')
ax.set_title('Waveguide Design', fontweight='bold', pad=8)
ax.grid(False)
plt.tight_layout()
plt.show()

lmd = torch.as_tensor(lmd*1e-9, device=device, dtype=torch.float64)
th_in_ic = torch.as_tensor(th_in_ic, device=device)
th_in_ic = th_in_ic.flatten(start_dim=1)
phi_in_ic = torch.as_tensor(phi_in_ic, device=device)
phi_in_ic = phi_in_ic.flatten(start_dim=1)
th_out_ic = torch.as_tensor(th_out_ic, device=device)
th_out_ic = th_out_ic.flatten(start_dim=1)
phi_out_ic = torch.as_tensor(phi_out_ic, device=device)
phi_out_ic = phi_out_ic.flatten(start_dim=1)
th_out_ic2 = torch.as_tensor(th_out_ic2, device=device)
th_out_ic2 = th_out_ic2.flatten(start_dim=1)
phi_out_ic2 = torch.as_tensor(phi_out_ic2, device=device)
phi_out_ic2 = phi_out_ic2.flatten(start_dim=1)
th_out_fc = torch.as_tensor(th_out_fc, device=device)
th_out_fc = th_out_fc.flatten(start_dim=1)
phi_out_fc = torch.as_tensor(phi_out_fc, device=device)
phi_out_fc = phi_out_fc.flatten(start_dim=1)
th_out_oc = torch.as_tensor(th_out_oc, device=device)
th_out_oc = th_out_oc.flatten(start_dim=1)
phi_out_oc = torch.as_tensor(phi_out_oc, device=device)
phi_out_oc = phi_out_oc.flatten(start_dim=1)

# waveguide
wg = RectWaveguide(x_min=-31.0, x_max=10.0, y_min=-8.0, y_max=23.0, t=t)

# orders
orders = torch.tensor([-2, -1, 0, 1, 2], device=device, dtype=torch.long)

# regions generation
ic_poly = torch.as_tensor(IC, device=device, dtype=torch.float64)
fc_polys = []
for i in range(len(FC_offset) - 1):
    a, b = int(FC_offset[i]), int(FC_offset[i+1])
    poly = FC[a:b, :]
    fc_polys.append(poly)
oc_polys = []
for i in range(len(OC_offset) - 1):
    a, b = int(OC_offset[i]), int(OC_offset[i+1])
    poly = OC[a:b, :]
    oc_polys.append(poly)

Lambda_ic = Lambda_ic * 1e-9
Lambda_fc = Lambda_fc * 1e-9
Lambda_oc = Lambda_oc * 1e-9
Lx = torch.tensor([Lambda_ic, Lambda_fc, Lambda_oc], device=device, dtype=torch.float64)
phi_ic = torch.as_tensor(phi_ic, device=device, dtype=torch.float64)
phi_fc = torch.as_tensor(phi_fc, device=device, dtype=torch.float64)
phi_oc = torch.as_tensor(phi_oc, device=device, dtype=torch.float64)
K_ic = torch.tensor([2*torch.pi/Lambda_ic*torch.cos(phi_ic), 2*torch.pi/Lambda_ic*torch.sin(phi_ic)], dtype=torch.float64)
K_fc = torch.tensor([2*torch.pi/Lambda_fc*torch.cos(phi_fc), 2*torch.pi/Lambda_fc*torch.sin(phi_fc)], dtype=torch.float64)
K_oc = torch.tensor([2*torch.pi/Lambda_oc*torch.cos(phi_oc), 2*torch.pi/Lambda_oc*torch.sin(phi_oc)], dtype=torch.float64)

regions = [GratingRegion(ic_poly, K_ic, phi_ic),]
for kk, poly_np in enumerate(fc_polys):
    fc_poly = torch.as_tensor(poly_np, device=device, dtype=torch.float64)
    regions.append(
        GratingRegion(fc_poly, K_fc, phi_fc)
    )
for kk, poly_np in enumerate(oc_polys):
    oc_poly = torch.as_tensor(poly_np, device=device, dtype=torch.float64)
    regions.append(
        GratingRegion(oc_poly, K_oc, phi_oc)
    )
partition = TopSurfacePartition(regions)

# differentiable RCWA model
Nx = 2**10
rcwa_model = SlantedDifferentiableRCWA1D_Efield_CKP(Nx=Nx).to(device)

# LUT model
slice_B = slice(0, 3)
slice_G = slice(3, 6)
slice_R = slice(6, 9)
def build_lut_model(lam_slice):
    return LUTModel_slant(
        partition=partition,
        rcwa_model=rcwa_model, lam_vec=lmd[lam_slice],
        n_wg = n_g, n_ridge = n_c, Lx = Lx,
        th_in_ic=th_in_ic[lam_slice], phi_in_ic=phi_in_ic[lam_slice],
        th_out_ic=th_out_ic[lam_slice], phi_out_ic=phi_out_ic[lam_slice],
        th_out_ic2=th_out_ic2[lam_slice], phi_out_ic2=phi_out_ic2[lam_slice],
        th_out_fc=th_out_fc[lam_slice], phi_out_fc=phi_out_fc[lam_slice],
        th_out_oc=th_out_oc[lam_slice], phi_out_oc=phi_out_oc[lam_slice],
        num_fc=num_FC, num_oc=num_OC
    ).to(device)
LUT_model_B = build_lut_model(slice_B)
LUT_model_G = build_lut_model(slice_G)
LUT_model_R = build_lut_model(slice_R)

# simulation model
sim = Simulator_nLUT_record(
    wg=wg, partition=partition, 
    th_in_ic=th_in_ic,
    lam_vec=lmd, orders=orders,
    n_wg = n_g, n_ridge = n_c,
    num_fc = num_FC, num_oc=num_OC,
    H = y_eb*10, W = x_eb*10, eye_relief=t-er, 
    eb_x0=x_eb0-x_eb/2, eb_x1=x_eb0+x_eb/2, eb_y0=y_eb0-y_eb/2, eb_y1=y_eb0+y_eb/2
    ).to(device)

# rays generation
num_perFOV = 1500
num_FOV = num_FOV_x * num_FOV_y
num_lmd = lmd.shape[0]
N_half = num_perFOV * num_FOV
N_base = N_half * 2
N_total = N_base * num_lmd

pos_half = torch.zeros((N_half, 3), device=device, dtype=torch.float64)
xy = sample_points_in_polygon(ic_poly, N_half, device)
pos_half[:, :2] = xy
pos_half[:, 2] = t-1e-5
pos_base = torch.cat([pos_half, pos_half.clone()], dim=0)

theta_half = th_in_ic[0].repeat_interleave(num_perFOV) 
phi_half   = phi_in_ic[0].repeat_interleave(num_perFOV)
dir_half = torch.stack([
    torch.sin(theta_half) * torch.cos(phi_half),
    torch.sin(theta_half) * torch.sin(phi_half),
    -torch.cos(theta_half)
], dim=1)
dir_half = normalize(dir_half)
dir_base = torch.cat([dir_half, dir_half.clone()], dim=0)

ray_id_half = torch.arange(num_FOV, device=device).repeat_interleave(num_perFOV)
ray_id_base = torch.cat([ray_id_half, ray_id_half.clone()], dim=0)

E_base = torch.zeros((N_base, 2), device=device, dtype=torch.complex64)
E_base[:N_half, 0] = 1 + 0j
E_base[N_half:, 1] = 1 + 0j

pos    = pos_base.repeat_interleave(num_lmd, dim=0)
dir    = dir_base.repeat_interleave(num_lmd, dim=0)
ray_id = ray_id_base.repeat_interleave(num_lmd)
E      = E_base.repeat_interleave(num_lmd, dim=0)

lmd_id = torch.arange(num_lmd, device=device).repeat(N_base)
state = torch.zeros((N_total,), device=device, dtype=torch.long)
eff   = torch.full((N_total,), 1.0, device=device, dtype=torch.float64)

# angle range: 0 ~ 45 degree
a_min = 0.0 * math.pi/180.0
a_max = 45.0 * math.pi/180.0

a_min_fc = 0.0 * math.pi/180.0
a_max_fc = 45.0 * math.pi/180.0

# thickness range: (m)
t_min = 10e-9
t_max = 800e-9

# fill factor range:
ff_min = 0.1
ff_max = 0.9

# start point of the optimization:
slant_ic = torch.tensor((a_min + a_max) / 2, device=device)
thick_ic = torch.tensor((t_min + t_max) / 2, device=device)
ff_ic    = torch.tensor((ff_min + ff_max) / 2, device=device)

slant_fc = torch.full((1,), (a_min_fc + a_max_fc) / 2, device=device)
thick_fc = torch.full((num_FC,), (t_min + t_max) / 2, device=device)
ff_fc    = torch.full((num_FC,), (ff_min + ff_max) / 2, device=device)

slant_oc = torch.full((1,), (a_min + a_max) / 2, device=device)
thick_oc = torch.full((num_OC,), (t_min + t_max) / 2, device=device)
ff_oc    = torch.full((num_OC,), (ff_min + ff_max) / 2, device=device)

# map initial physical values to raw parameters, then enable gradient
slant_ic_raw = inv_sigmoid_range(slant_ic, a_min, a_max).detach().clone().requires_grad_(True)
thick_ic_raw = inv_sigmoid_range(thick_ic, t_min, t_max).detach().clone().requires_grad_(True)
ff_ic_raw    = inv_sigmoid_range(ff_ic,    ff_min, ff_max).detach().clone().requires_grad_(True)
slant_fc_raw = inv_sigmoid_range(slant_fc, a_min_fc, a_max_fc).detach().clone().requires_grad_(True)
thick_fc_raw = inv_sigmoid_range(thick_fc, t_min, t_max).detach().clone().requires_grad_(True)
ff_fc_raw    = inv_sigmoid_range(ff_fc,    ff_min, ff_max).detach().clone().requires_grad_(True)
slant_oc_raw = inv_sigmoid_range(slant_oc, a_min, a_max).detach().clone().requires_grad_(True)
thick_oc_raw = inv_sigmoid_range(thick_oc, t_min, t_max).detach().clone().requires_grad_(True)
ff_oc_raw    = inv_sigmoid_range(ff_oc,  ff_min, ff_max).detach().clone().requires_grad_(True)

optimizer = torch.optim.Adam(
    [slant_ic_raw, thick_ic_raw, ff_ic_raw, slant_fc_raw, thick_fc_raw, ff_fc_raw, slant_oc_raw, thick_oc_raw, ff_oc_raw],
    lr=0.05
)
min_lr = 0.01

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=70, gamma=0.5
)

plt.ion()  # 开启交互模式

fig, ax = plt.subplots()
line_loss, = ax.plot([], [], label='Loss')

ax.set_xlabel('Step')
ax.set_ylabel('Loss')
ax.legend()

rays = []
for _ in range(10):
    pos_half = torch.zeros((N_half, 3), device=device, dtype=torch.float64)
    xy = sample_points_in_polygon(ic_poly, N_half, device)
    pos_half[:, :2] = xy
    pos_half[:, 2] = t-1e-5
    pos_base = torch.cat([pos_half, pos_half.clone()], dim=0)
    pos    = pos_base.repeat_interleave(num_lmd, dim=0)
    rays.append(Rays(pos=pos, dir=dir, E=E, ray_id=ray_id, lmd_id=lmd_id, state=state, eff=eff).to(device=device))

history = {
    "loss": [],
    "eff": [],
    "cv_fov": [],
    "cv_color": [],
    "cv_eb": [],
    "lr": [],

    "slant_ic": [],
    "thick_ic": [],
    "ff_ic": [],

    "slant_fc": [],
    "thick_fc": [],
    "ff_fc": [],

    "slant_oc": [],
    "thick_oc": [],
    "ff_oc": []
}

today = date.today().isoformat()
max_steps = 4000
target_hits_perFoV = 300
for step in range(max_steps):
    t0 = time.time()
    optimizer.zero_grad()

    with torch.no_grad():
        slant_ic = sigmoid_range(slant_ic_raw, a_min, a_max)
        thick_ic = sigmoid_range(thick_ic_raw, t_min, t_max)
        ff_ic    = sigmoid_range(ff_ic_raw, ff_min, ff_max)
        slant_fc = sigmoid_range(slant_fc_raw, a_min_fc, a_max_fc)
        thick_fc = sigmoid_range(thick_fc_raw, t_min, t_max)
        ff_fc    = sigmoid_range(ff_fc_raw, ff_min, ff_max)
        slant_oc = sigmoid_range(slant_oc_raw, a_min, a_max)
        thick_oc = sigmoid_range(thick_oc_raw, t_min, t_max)
        ff_oc    = sigmoid_range(ff_oc_raw, ff_min, ff_max)
        
        J_initial_B, J_tables_B = LUT_model_B(
            slant_ic=slant_ic, thick_ic=thick_ic, ff_ic=ff_ic,
            slant_fc=slant_fc.repeat(num_FC), thick_fc=thick_fc, ff_fc=ff_fc,
            slant_oc=slant_oc.repeat(num_OC), thick_oc=thick_oc, ff_oc=ff_oc
        )
        J_initial_G, J_tables_G = LUT_model_G(
            slant_ic=slant_ic, thick_ic=thick_ic, ff_ic=ff_ic,
            slant_fc=slant_fc.repeat(num_FC), thick_fc=thick_fc, ff_fc=ff_fc,
            slant_oc=slant_oc.repeat(num_OC), thick_oc=thick_oc, ff_oc=ff_oc
        )
        J_initial_R, J_tables_R = LUT_model_R(
            slant_ic=slant_ic, thick_ic=thick_ic, ff_ic=ff_ic,
            slant_fc=slant_fc.repeat(num_FC), thick_fc=thick_fc, ff_fc=ff_fc,
            slant_oc=slant_oc.repeat(num_OC), thick_oc=thick_oc, ff_oc=ff_oc
        )

        rays_hit, hit_path_table, _ = collect_eyebox_rays2(
                sim=sim,
                Rays_model=Rays,
                rays_list=rays,
                J_initial=torch.cat([J_initial_B, J_initial_G, J_initial_R], dim=0),
                J_tables=torch.cat([J_tables_B, J_tables_G, J_tables_R], dim=2),
                target_hits=N_total/num_perFOV*target_hits_perFoV,
                num_bounces=1000
            )
        torch.cuda.empty_cache()

    J_initial_B_leaf = J_initial_B.detach().requires_grad_(True)
    J_initial_G_leaf = J_initial_G.detach().requires_grad_(True)
    J_initial_R_leaf = J_initial_R.detach().requires_grad_(True)
    J_tables_B_leaf  = J_tables_B.detach().requires_grad_(True)
    J_tables_G_leaf  = J_tables_G.detach().requires_grad_(True)
    J_tables_R_leaf  = J_tables_R.detach().requires_grad_(True)

    eyebox = sim.forward(
        rays=rays_hit.clone(),
        hit_path_table=hit_path_table,
        J_initial=torch.cat([J_initial_B_leaf, J_initial_G_leaf, J_initial_R_leaf], dim=0),
        J_tables=torch.cat([J_tables_B_leaf, J_tables_G_leaf, J_tables_R_leaf], dim=2),
        num_bounces=1000
    )

    Eff, CV_EB, CV_FoV, CV_color, CV_FoV_center, CV_FoV_uniform, CV_color_center, CV_color_uniform, CV_inter, CV_intra = evaluate_eyebox_cv_torch_9lam(eyebox, num_FOV_x, num_FOV_y)
    Eff = Eff/(N_total/num_perFOV*target_hits_perFoV)

    loss = -Eff + 0.04 * CV_FoV + 0.04 * CV_color + 0.01 * CV_EB
    loss.backward()
    torch.cuda.empty_cache()

    grad_J_initial_B = J_initial_B_leaf.grad.detach()
    grad_J_initial_G = J_initial_G_leaf.grad.detach()
    grad_J_initial_R = J_initial_R_leaf.grad.detach()
    grad_J_tables_B  = J_tables_B_leaf.grad.detach()
    grad_J_tables_G  = J_tables_G_leaf.grad.detach()
    grad_J_tables_R  = J_tables_R_leaf.grad.detach()

    slant_ic = sigmoid_range(slant_ic_raw, a_min, a_max)
    thick_ic = sigmoid_range(thick_ic_raw, t_min, t_max)
    ff_ic    = sigmoid_range(ff_ic_raw, ff_min, ff_max)
    slant_fc = sigmoid_range(slant_fc_raw, a_min_fc, a_max_fc)
    thick_fc = sigmoid_range(thick_fc_raw, t_min, t_max)
    ff_fc    = sigmoid_range(ff_fc_raw, ff_min, ff_max)
    slant_oc = sigmoid_range(slant_oc_raw, a_min, a_max)
    thick_oc = sigmoid_range(thick_oc_raw, t_min, t_max)
    ff_oc    = sigmoid_range(ff_oc_raw, ff_min, ff_max)
    J_initial_B, J_tables_B = LUT_model_B(
            slant_ic=slant_ic, thick_ic=thick_ic, ff_ic=ff_ic,
            slant_fc=slant_fc.repeat(num_FC), thick_fc=thick_fc, ff_fc=ff_fc,
            slant_oc=slant_oc.repeat(num_OC), thick_oc=thick_oc, ff_oc=ff_oc
        )
    torch.autograd.backward(
        [J_initial_B, J_tables_B],
        [grad_J_initial_B, grad_J_tables_B]
    )
    torch.cuda.empty_cache()

    slant_ic = sigmoid_range(slant_ic_raw, a_min, a_max)
    thick_ic = sigmoid_range(thick_ic_raw, t_min, t_max)
    ff_ic    = sigmoid_range(ff_ic_raw, ff_min, ff_max)
    slant_fc = sigmoid_range(slant_fc_raw, a_min_fc, a_max_fc)
    thick_fc = sigmoid_range(thick_fc_raw, t_min, t_max)
    ff_fc    = sigmoid_range(ff_fc_raw, ff_min, ff_max)
    slant_oc = sigmoid_range(slant_oc_raw, a_min, a_max)
    thick_oc = sigmoid_range(thick_oc_raw, t_min, t_max)
    ff_oc    = sigmoid_range(ff_oc_raw, ff_min, ff_max)
    J_initial_G, J_tables_G = LUT_model_G(
            slant_ic=slant_ic, thick_ic=thick_ic, ff_ic=ff_ic,
            slant_fc=slant_fc.repeat(num_FC), thick_fc=thick_fc, ff_fc=ff_fc,
            slant_oc=slant_oc.repeat(num_OC), thick_oc=thick_oc, ff_oc=ff_oc
        )
    torch.autograd.backward(
        [J_initial_G, J_tables_G],
        [grad_J_initial_G, grad_J_tables_G]
    )
    torch.cuda.empty_cache()

    slant_ic = sigmoid_range(slant_ic_raw, a_min, a_max)
    thick_ic = sigmoid_range(thick_ic_raw, t_min, t_max)
    ff_ic    = sigmoid_range(ff_ic_raw, ff_min, ff_max)
    slant_fc = sigmoid_range(slant_fc_raw, a_min_fc, a_max_fc)
    thick_fc = sigmoid_range(thick_fc_raw, t_min, t_max)
    ff_fc    = sigmoid_range(ff_fc_raw, ff_min, ff_max)
    slant_oc = sigmoid_range(slant_oc_raw, a_min, a_max)
    thick_oc = sigmoid_range(thick_oc_raw, t_min, t_max)
    ff_oc    = sigmoid_range(ff_oc_raw, ff_min, ff_max)
    J_initial_R, J_tables_R = LUT_model_R(
            slant_ic=slant_ic, thick_ic=thick_ic, ff_ic=ff_ic,
            slant_fc=slant_fc.repeat(num_FC), thick_fc=thick_fc, ff_fc=ff_fc,
            slant_oc=slant_oc.repeat(num_OC), thick_oc=thick_oc, ff_oc=ff_oc
        )
    torch.autograd.backward(
        [J_initial_R, J_tables_R],
        [grad_J_initial_R, grad_J_tables_R]
    )
    torch.cuda.empty_cache()

    optimizer.step()
    scheduler.step()

    for param_group in optimizer.param_groups:
        param_group['lr'] = max(param_group['lr'], min_lr)
    
    dt = time.time() - t0
    current_lr = optimizer.param_groups[0]['lr']
    
    print(f"step: {step+1}, time: {dt:.2f}s, lr={current_lr:.6g}, loss: {loss.item():.6g}, "
          f"eff: {Eff.item():.6g}, CV_FoV: {CV_FoV.item():.6g}, CV_color: {CV_color.item():.6g}, CV_EB: {CV_EB.item():.6g}, "
          f"CV_FoV_center: {CV_FoV_center.item():.6g}, CV_color_center: {CV_color_center.item():.6g}, CV_inter: {CV_inter.item():.6g}, CV_intra: {CV_intra.item():.6g}")
    
    print(f"slant_ic: {slant_ic.item()*180.0/math.pi:.2f} deg, thick_ic: {thick_ic.item()*1e9:.2f} nm, ff_ic: {ff_ic.item():.2f}")

    print(f"slant_fc: {slant_fc.item()*180.0/math.pi:.2f} deg")
    print("thick_fc (nm):", [f"{x:.3f}" for x in (thick_fc.detach().cpu() * 1e9).tolist()])
    print("ff_fc:", [f"{x:.3f}" for x in ff_fc.detach().cpu().tolist()])

    print(f"slant_oc: {slant_oc.item()*180.0/math.pi:.2f} deg")
    print("thick_oc (nm):", [f"{x:.3f}" for x in (thick_oc.detach().cpu() * 1e9).tolist()])
    print("ff_oc:", [f"{x:.3f}" for x in ff_oc.detach().cpu().tolist()])
    print(" ")

    history["loss"].append(loss.item())
    history["eff"].append(Eff.item())
    history["cv_fov"].append(CV_FoV.item())
    history["cv_color"].append(CV_color.item())
    history["cv_eb"].append(CV_EB.item())
    history["lr"].append(current_lr)

    history["slant_ic"].append(slant_ic.item())
    history["thick_ic"].append(thick_ic.item())
    history["ff_ic"].append(ff_ic.item())

    history["slant_fc"].append(slant_fc.item())
    history["thick_fc"].append((thick_fc.detach().cpu().numpy()))
    history["ff_fc"].append(ff_fc.detach().cpu().numpy())

    history["slant_oc"].append(slant_oc.item())
    history["thick_oc"].append((thick_oc.detach().cpu().numpy()))
    history["ff_oc"].append(ff_oc.detach().cpu().numpy())

    line_loss.set_data(range(len(history["loss"])), history["loss"])
    ax.relim()
    ax.autoscale_view()

    fig.canvas.draw()
    fig.canvas.flush_events()

    if (step+1) % 10 == 0:
        np.savez(
            f"slanted_2d_optimization_history_{today}.npz",
            **{k: np.array(v, dtype=object) for k, v in history.items()}
        )