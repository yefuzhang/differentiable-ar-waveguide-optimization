import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


device = "cuda" if torch.cuda.is_available() else "cpu"


class SRGPermittivity(nn.Module):
    def __init__(self, Nx, Nz, smooth=0.5):
        super().__init__()
        self.Nx = int(Nx)
        self.Nz = int(Nz)
        self.smooth = float(smooth)

    @staticmethod
    def soft_interval(x, left, right, s):
        # x: (X,1), left/right: (1,Nz) -> broadcast => (X,Nz)
        return torch.sigmoid((x - left) / s) * torch.sigmoid((right - x) / s)

    def forward(self, n_groove, n_ridge, front, back, fill_factor, Lx, d):
        if not torch.is_tensor(Lx):
            Lx = torch.tensor(Lx, dtype=torch.float32)
        device = Lx.device
        dtype  = Lx.dtype

        # permittivity
        er_ridge  = n_ridge**2
        er_groove = n_groove**2

        dz = d / self.Nz
        z = (torch.arange(self.Nz, device=device, dtype=dtype) * dz).view(1, self.Nz)  # (1,Nz)

        # critical points
        x1 = torch.zeros((), device=device, dtype=dtype)
        x2 = x1 + fill_factor * Lx

        # trapezoid boundaries
        left  = z * torch.tan(front) + x1      # (1,Nz)
        right = z * torch.tan(back)  + x2      # (1,Nz)

        x7 = torch.linspace(-3.0 * Lx, 4.0 * Lx, 7 * self.Nx, device=device, dtype=dtype)
        x7 = x7.view(7 * self.Nx, 1)  # (7Nx,1)

        dx_eff = (4.0 * Lx - (-3.0 * Lx)) / (7 * self.Nx - 1)  # (7Lx)/(7Nx-1)
        s = self.smooth * dx_eff + 1e-12

        m7 = self.soft_interval(x7, left, right, s)  # (7Nx, Nz)

        m_blocks = m7.view(7, self.Nx, self.Nz)  # (7, Nx, Nz)

        m = 1.0 - torch.prod(1.0 - m_blocks, dim=0)  # (Nx, Nz)

        # permittivity field
        ER = er_groove + m * (er_ridge - er_groove)

        # layer thicknesses
        Lz = dz * torch.ones(self.Nz, device=device, dtype=dtype)

        ER = torch.flip(ER, dims=[1])

        return ER, Lz


class DifferentiableRCWA1D_Efield(nn.Module):
    def __init__(self, M: int = 5, eps_reg: float = 0.0):
        super().__init__()
        self.M = int(M)
        self.P = 2 * self.M + 1
        self.NH = self.P
        self.eps_reg = float(eps_reg)

    @staticmethod
    def soft_eps(x, eps=1e-12):
        return x + eps * torch.tanh(x / eps)

    @staticmethod
    def _normalize_pol(te, tm):
        norm = torch.sqrt(torch.abs(te)**2 + torch.abs(tm)**2)
        return te / norm, tm / norm

    @staticmethod
    def convmat_1d_torch_batch(Ax: torch.Tensor, P: int) -> torch.Tensor:
        Nx, NLAY = Ax.shape
        device = Ax.device

        p = torch.arange(-P // 2, -P // 2 + P, device=device)

        A_fft = torch.fft.fftshift(torch.fft.fft(Ax, dim=0), dim=0) / Nx

        p0 = Nx // 2
        dp = p[:, None] - p[None, :]
        idx = p0 + dp

        idx_clamped = torch.clamp(idx, 0, Nx - 1).to(torch.long)
        mask = ((idx >= 0) & (idx < Nx)).to(A_fft.dtype)

        C = A_fft[idx_clamped.reshape(-1), :]
        C = C.reshape(P, P, NLAY) * mask[..., None]
        C = C.permute(2, 0, 1).contiguous()

        return C

    @staticmethod
    def fix_phase(matrix):
        max_idx = torch.argmax(torch.abs(matrix), dim=-2, keepdim=True)
        max_val = torch.gather(matrix, dim=-2, index=max_idx)
        phase_factor = torch.conj(max_val) / (torch.abs(max_val) + 1e-12)
        return matrix * phase_factor

    @staticmethod
    def star_torch(SA, SB):
        ref = SA["S11"]

        *B_dims, n = ref.shape[:-1]
        I = torch.eye(n, dtype=ref.dtype, device=ref.device).expand(*B_dims, n, n)

        A1 = I - SB["S11"] @ SA["S22"]
        A2 = I - SA["S22"] @ SB["S11"]

        S11 = SA["S11"] + SA["S12"] @ torch.linalg.solve(A1, SB["S11"] @ SA["S21"])
        S12 = SA["S12"] @ torch.linalg.solve(A1, SB["S12"])
        S21 = SB["S21"] @ torch.linalg.solve(A2, SA["S21"])
        S22 = SB["S22"] + SB["S21"] @ torch.linalg.solve(A2, SA["S22"] @ SB["S12"])

        return {"S11": S11, "S12": S12, "S21": S21, "S22": S22}

    def forward(
        self,
        Lx: float,
        lam0: float,
        theta: torch.Tensor,
        phi: torch.Tensor,
        te: torch.Tensor,
        tm: torch.Tensor,
        n1: float,
        n2: float,
        ER: torch.Tensor,
        Lz: torch.Tensor,
    ):
        device = ER.device
        ctype = torch.complex128 if ER.dtype in (torch.float64, torch.complex128) else torch.complex64
        rtype = torch.float64 if ctype == torch.complex128 else torch.float32

        theta = torch.atleast_1d(torch.as_tensor(theta, device=device, dtype=rtype))
        phi = torch.atleast_1d(torch.as_tensor(phi, device=device, dtype=rtype))

        te = torch.atleast_1d(torch.as_tensor(te, device=device, dtype=ctype))
        tm = torch.atleast_1d(torch.as_tensor(tm, device=device, dtype=ctype))
        te, tm = self._normalize_pol(te, tm)

        M, P, NH = self.M, self.P, self.NH
        # NLAY = Lz.numel()

        # Conv Mats
        ERC = self.convmat_1d_torch_batch(ER, P)

        # K-vectors
        ur1, ur2 = 1.0, 1.0
        er1, er2 = n1**2, n2**2
        k0 = 2.0 * torch.pi / torch.as_tensor(lam0, device=device, dtype=rtype)

        kinc = n1 * torch.stack([
            torch.sin(theta) * torch.cos(phi),
            torch.sin(theta) * torch.sin(phi),
            torch.cos(theta)
        ], dim=-1)

        m = torch.arange(-M, M + 1, device=device, dtype=rtype)
        kx = kinc[:, 0:1] + (2.0 * torch.pi * m[None, :]) / (k0 * Lx)
        ky0 = kinc[:, 1:2]
        kx, ky0 = self.soft_eps(kx), self.soft_eps(ky0)

        I = torch.eye(NH, dtype=ctype, device=device).expand(theta.size(0), NH, NH)
        Kx = torch.diag_embed(kx.to(ctype))
        Ky = ky0.to(ctype).unsqueeze(-1) * I

        # Kz and Q0
        Kzref = -torch.conj(torch.sqrt((er1 * ur1 + 0j) * I - Kx @ Kx - Ky @ Ky + 1e-12))
        Kztrn =  torch.conj(torch.sqrt((er2 * ur2 + 0j) * I - Kx @ Kx - Ky @ Ky + 1e-12))

        Q0 = torch.cat([
            torch.cat([Kx @ Ky, I + Ky @ Ky], dim=-1),
            torch.cat([-(I + Kx @ Kx), -Kx @ Ky], dim=-1)
        ], dim=-2)

        II = torch.eye(2 * NH, dtype=ctype, device=device).expand(theta.size(0), 2 * NH, 2 * NH)
        # ZZ = torch.zeros((theta.size(0), 2 * NH, 2 * NH), dtype=ctype, device=device)
        W0, V0 = II, -1j * Q0

        # Internal Layers SG
        batch_angle = Kx.size(0)
        n_lay = ERC.size(0)
        nh = ERC.size(1)

        SG = {
            "S11": torch.zeros((batch_angle, 2 * nh, 2 * nh), dtype=ctype, device=device),
            "S12": torch.eye(2 * nh, dtype=ctype, device=device).unsqueeze(0).expand(batch_angle, 2 * nh, 2 * nh),
            "S21": torch.eye(2 * nh, dtype=ctype, device=device).unsqueeze(0).expand(batch_angle, 2 * nh, 2 * nh),
            "S22": torch.zeros((batch_angle, 2 * nh, 2 * nh), dtype=ctype, device=device)
        }

        k0_c = k0.to(ctype)

        for k in range(n_lay):
            # current layer permittivity convolution matrix: (nh, nh)
            E_k = ERC[k].unsqueeze(0).expand(batch_angle, nh, nh)   # (batch_angle, nh, nh)
            Lz_k = Lz[k].to(ctype)                                  # scalar

            # ----- P matrix -----
            E_inv_Ky = torch.linalg.solve(E_k, Ky)
            E_inv_Kx = torch.linalg.solve(E_k, Kx)

            row1_P = torch.cat([
                Kx @ E_inv_Ky,
                I - Kx @ E_inv_Kx
            ], dim=-1)

            row2_P = torch.cat([
                Ky @ E_inv_Ky - I,
                -Ky @ E_inv_Kx
            ], dim=-1)

            Pmat = torch.cat([row1_P, row2_P], dim=-2)   # (batch_angle, 2nh, 2nh)

            # ----- Q matrix -----
            row1_Q = torch.cat([
                Kx @ Ky,
                E_k - Kx @ Kx
            ], dim=-1)

            row2_Q = torch.cat([
                Ky @ Ky - E_k,
                -Ky @ Kx
            ], dim=-1)

            Qm = torch.cat([row1_Q, row2_Q], dim=-2)     # (batch_angle, 2nh, 2nh)

            # ----- eigen decomposition -----
            OMEGA2 = Pmat @ Qm
            lam2, W = torch.linalg.eig(OMEGA2)
            W = self.fix_phase(W)

            lam = torch.sqrt(lam2 + 1e-12j)
            V = Qm @ (W * (1.0 / (lam.unsqueeze(-2) + 1e-12)))

            # ----- A / B -----
            aa = torch.linalg.solve(W, W0)
            bb = torch.linalg.solve(V, V0)
            A = aa + bb
            B = aa - bb

            # ----- propagation matrix X -----
            exp_diag = torch.exp(-lam * k0_c * Lz_k)     # (batch_angle, 2nh)
            X = torch.diag_embed(exp_diag)                # (batch_angle, 2nh, 2nh)

            # ----- scattering matrix of current layer -----
            A_inv_XB = torch.linalg.solve(A, X @ B)
            A_inv_XA = torch.linalg.solve(A, X @ A)
            A_inv_B  = torch.linalg.solve(A, B)

            denom_mat = A - (X @ B) @ A_inv_XB

            S11_k = torch.linalg.solve(denom_mat, (X @ B) @ A_inv_XA - B)
            S12_k = torch.linalg.solve(denom_mat, X @ (A - B @ A_inv_B))

            S_layer = {
                "S11": S11_k,
                "S12": S12_k,
                "S21": S12_k,
                "S22": S11_k
            }

            SG = self.star_torch(SG, S_layer)

        # Boundary Connect
        def get_boundary_S(er, ur, Kz, side='ref'):
            Qi = (1.0 / ur) * torch.cat([
                torch.cat([Kx @ Ky, er * I - Kx @ Kx], dim=-1),
                torch.cat([Ky @ Ky - er * I, -Ky @ Kx], dim=-1)
            ], dim=-2)

            kz_vec = torch.diagonal(Kz, dim1=-2, dim2=-1)
            inv_lam_full = 1.0 / ((1j * kz_vec if side=='trn' else -1j * kz_vec) + 1e-12)
            inv_lam_full = inv_lam_full.repeat(1, 2).unsqueeze(-2)
            Vi = inv_lam_full * Qi

            aa, bb = II, torch.linalg.solve(V0, Vi)
            A, B = aa + bb, aa - bb
            Ainv = torch.linalg.solve(A, II)

            if side == 'ref':
                return {"S11": -Ainv @ B, "S12": 2 * Ainv, "S21": 0.5 * (A - B @ Ainv @ B), "S22": B @ Ainv}
            else:
                return {"S11": B @ Ainv, "S12": 0.5 * (A - B @ Ainv @ B), "S21": 2 * Ainv, "S22": -Ainv @ B}

        SR = get_boundary_S(er1, ur1, Kzref, 'ref')
        ST = get_boundary_S(er2, ur2, Kztrn, 'trn')

        SG = self.star_torch(SR, SG)
        SG = self.star_torch(SG, ST)

        # Source
        delta = Kx.new_zeros((theta.size(0), NH, 1))
        delta[:, NH // 2, 0] = 1.0

        n_hat = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=rtype).view(1, 3).expand(theta.size(0), 3)
        ate = torch.linalg.cross(kinc, n_hat)
        mask_zero = (theta < 1e-9).unsqueeze(-1)
        ate = torch.where(mask_zero, kinc.new_tensor([0.0, 1.0, 0.0]).expand_as(ate), ate)
        ate = ate / (torch.linalg.norm(ate, dim=-1, keepdim=True) + 1e-12)
        atm = torch.linalg.cross(ate, kinc)
        atm = atm / (torch.linalg.norm(atm, dim=-1, keepdim=True) + 1e-12)

        EP = te.unsqueeze(-1) * ate.to(ctype) + tm.unsqueeze(-1) * atm.to(ctype)

        esrc = Kx.new_zeros((theta.size(0), 2*NH, 1))
        esrc[:, :NH, 0] = EP[:, 0:1] * delta[:, :, 0]
        esrc[:, NH:, 0] = EP[:, 1:2] * delta[:, :, 0]

        csrc = esrc
        cref = SG["S11"] @ csrc
        ctrn = SG["S21"] @ csrc

        rx, ry = cref[:, :NH, 0], cref[:, NH:, 0]
        tx, ty = ctrn[:, :NH, 0], ctrn[:, NH:, 0]

        kx_diag = torch.diagonal(Kx, dim1=-2, dim2=-1)
        ky_diag = torch.diagonal(Ky, dim1=-2, dim2=-1)
        kzref_v = torch.diagonal(Kzref, dim1=-2, dim2=-1)
        kztrn_v = torch.diagonal(Kztrn, dim1=-2, dim2=-1)

        rz = -(1.0 / (kzref_v + 1e-12)) * (kx_diag * rx + ky_diag * ry)
        tz = -(1.0 / (kztrn_v + 1e-12)) * (kx_diag * tx + ky_diag * ty)

        # Build per-order k-vectors: (Nang, NH, 3) for torch.linalg.cross
        Kref_NH3 = torch.stack([kx_diag, ky_diag, kzref_v], dim=-1)  # (Nang, NH, 3)
        Ktrn_NH3 = torch.stack([kx_diag, ky_diag, kztrn_v], dim=-1)  # (Nang, NH, 3)

        n_neg = -n_hat  # (Nang, 3)
        n_pos =  n_hat  # (Nang, 3)

        # Broadcast normals to (Nang, NH, 3)
        nneg_NH3 = n_neg[:, None, :].expand_as(Kref_NH3).to(Kref_NH3.dtype)
        npos_NH3 = n_pos[:, None, :].expand_as(Ktrn_NH3).to(Ktrn_NH3.dtype)

        # ---- Reflection TE basis: teref_hat = normalize( Kref x (-n_hat) )
        teref_hat = torch.linalg.cross(Kref_NH3, nneg_NH3, dim=-1)  # (Nang, NH, 3)

        # fallback if cross is (near) zero: set to [0,1,0]
        te_fallback = teref_hat.new_tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand_as(teref_hat)
        te_norm = torch.linalg.norm(teref_hat, dim=-1, keepdim=True)  # (Nang, NH, 1)
        mask_te_zero = te_norm < 1e-9
        teref_hat = torch.where(mask_te_zero, te_fallback, teref_hat)
        teref_hat = teref_hat / (torch.linalg.norm(teref_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Reflection TM basis: tmref_hat = normalize( teref_hat x Kref )
        tmref_hat = torch.linalg.cross(teref_hat, Kref_NH3, dim=-1)
        tmref_hat = tmref_hat / (torch.linalg.norm(tmref_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Transmission TE basis: tetrn_hat = normalize( Kref x (+n_hat) )
        # (matches your numpy: cross(Kref.T, tile(n_hat)))
        tetrn_hat = torch.linalg.cross(Kref_NH3, npos_NH3, dim=-1)  # (Nang, NH, 3)

        te_norm_t = torch.linalg.norm(tetrn_hat, dim=-1, keepdim=True)
        mask_te_zero_t = te_norm_t < 1e-9
        tetrn_hat = torch.where(mask_te_zero_t, te_fallback, tetrn_hat)
        tetrn_hat = tetrn_hat / (torch.linalg.norm(tetrn_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Transmission TM basis: tmtrn_hat = normalize( tetrn_hat x Ktrn )
        tmtrn_hat = torch.linalg.cross(tetrn_hat, Ktrn_NH3, dim=-1)
        tmtrn_hat = tmtrn_hat / (torch.linalg.norm(tmtrn_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Build E vectors: (Nang, NH, 3) complex
        Eref_NH3 = torch.stack([rx, ry, rz], dim=-1)  # (Nang, NH, 3)
        Etrn_NH3 = torch.stack([tx, ty, tz], dim=-1)

        # ---- Project onto TE/TM (complex amplitudes): sum(conj(E) * e_hat)
        # (matches your numpy: E_te = sum(conj(E) * te_hat))
        E_te_ref = torch.sum(torch.conj(Eref_NH3) * teref_hat.to(dtype=Eref_NH3.dtype), dim=-1)  # (Nang, NH)
        E_tm_ref = torch.sum(torch.conj(Eref_NH3) * tmref_hat.to(dtype=Eref_NH3.dtype), dim=-1)  # (Nang, NH)
        E_te_trn = torch.sum(torch.conj(Etrn_NH3) * tetrn_hat.to(dtype=Etrn_NH3.dtype), dim=-1)  # (Nang, NH)
        E_tm_trn = torch.sum(torch.conj(Etrn_NH3) * tmtrn_hat.to(dtype=Etrn_NH3.dtype), dim=-1)  # (Nang, NH)

        return E_te_ref, E_tm_ref, E_te_trn, E_tm_trn


class SlantedDifferentiableRCWA1D_Efield_CKP(nn.Module):
    def __init__(self, Nx: int, M: int = 4, smooth=0.5, eps_reg: float = 0.0):
        super().__init__()
        self.Nx = int(Nx)
        self.M = int(M)
        self.smooth = float(smooth)
        self.P = 2 * self.M + 1
        self.NH = self.P
        self.eps_reg = float(eps_reg)

    @staticmethod
    def soft_eps(x, eps=1e-12):
        return x + eps * torch.tanh(x / eps)
    
    @staticmethod
    def soft_interval(x, left, right, s):
        # x: (X,1), left/right: (1,Nz) -> broadcast => (X,Nz)
        return torch.sigmoid((x - left) / s) * torch.sigmoid((right - x) / s)

    @staticmethod
    def _normalize_pol(te, tm):
        norm = torch.sqrt(torch.abs(te)**2 + torch.abs(tm)**2)
        return te / norm, tm / norm

    @staticmethod
    def convmat_1d_torch_batch(Ax: torch.Tensor, P: int) -> torch.Tensor:
        Nx, NLAY = Ax.shape
        device = Ax.device

        p = torch.arange(-P // 2, -P // 2 + P, device=device)

        A_fft = torch.fft.fftshift(torch.fft.fft(Ax, dim=0), dim=0) / Nx

        p0 = Nx // 2
        dp = p[:, None] - p[None, :]
        idx = p0 + dp

        idx_clamped = torch.clamp(idx, 0, Nx - 1).to(torch.long)
        mask = ((idx >= 0) & (idx < Nx)).to(A_fft.dtype)

        C = A_fft[idx_clamped.reshape(-1), :]
        C = C.reshape(P, P, NLAY) * mask[..., None]
        C = C.permute(2, 0, 1).contiguous()

        return C

    @staticmethod
    def star_torch(SA, SB):
        ref = SA["S11"]

        *B_dims, n = ref.shape[:-1]
        I = torch.eye(n, dtype=ref.dtype, device=ref.device).expand(*B_dims, n, n)

        A1 = I - SB["S11"] @ SA["S22"]
        A2 = I - SA["S22"] @ SB["S11"]

        S11 = SA["S11"] + SA["S12"] @ torch.linalg.solve(A1, SB["S11"] @ SA["S21"])
        S12 = SA["S12"] @ torch.linalg.solve(A1, SB["S12"])
        S21 = SB["S21"] @ torch.linalg.solve(A2, SA["S21"])
        S22 = SB["S22"] + SB["S21"] @ torch.linalg.solve(A2, SA["S22"] @ SB["S12"])

        return {"S11": S11, "S12": S12, "S21": S21, "S22": S22}

    @staticmethod
    def transfer_to_scatter(T, eps=1e-12):
        # T: (B, 4nh2, 4nh2) in wave-basis with blocks (2nh x 2nh)
        # [ d ] = [T11 T12][ a ]
        # [ b ]   [T21 T22][ c ]
        B, N, _ = T.shape
        nh2 = N // 2

        T11 = T[:, :nh2, :nh2]
        T12 = T[:, :nh2, nh2:]
        T21 = T[:, nh2:, :nh2]
        T22 = T[:, nh2:, nh2:]

        I = torch.eye(nh2, dtype=T.dtype, device=T.device).expand(B, nh2, nh2)

        invT22_T21 = torch.linalg.solve(T22 + eps*I, T21)
        invT22_I   = torch.linalg.solve(T22 + eps*I, I)

        S11 = -invT22_T21
        S12 =  invT22_I
        S21 =  T11 - T12 @ invT22_T21
        S22 =  T12 @ invT22_I
        return {"S11": S11, "S12": S12, "S21": S21, "S22": S22}
    
    @staticmethod
    def fix_phase(matrix):
        max_idx = torch.argmax(torch.abs(matrix), dim=-2, keepdim=True)
        max_val = torch.gather(matrix, dim=-2, index=max_idx)
        phase_factor = torch.conj(max_val) / (torch.abs(max_val) + 1e-12)
        return matrix * phase_factor

    @staticmethod
    def as_r(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    @staticmethod
    def as_c(x):
        return torch.as_tensor(x, device=device, dtype=torch.complex128)

    @staticmethod
    def soft_interval(x, left, right, s):
        return torch.sigmoid((x - left)/s) * torch.sigmoid((right - x)/s)

    def forward(
        self,
        Lx: float,
        lam0: float,
        theta: torch.Tensor,
        phi: torch.Tensor,
        te: torch.Tensor,
        tm: torch.Tensor,
        n1: float,
        n2: float,
        n_groove: float,
        n_ridge: float,
        fill_factor: float,
        slant_angle: float,
        d_total: float,
    ):
        device = theta.device
        ctype = torch.complex128
        rtype = torch.float64

        Nz = int(torch.ceil(d_total.detach() / 1e-6 / 0.02).item())
        if slant_angle == 0.0:
            Nz = 1

        theta = torch.atleast_1d(torch.as_tensor(theta, device=device, dtype=rtype))
        phi = torch.atleast_1d(torch.as_tensor(phi, device=device, dtype=rtype))

        te = torch.atleast_1d(torch.as_tensor(te, device=device, dtype=ctype))
        tm = torch.atleast_1d(torch.as_tensor(tm, device=device, dtype=ctype))
        te, tm = self._normalize_pol(te, tm)

        M, P, NH = self.M, self.P, self.NH

        # K-vectors
        ur1, ur2 = 1.0, 1.0
        er1, er2 = n1**2, n2**2
        k0 = 2.0 * torch.pi / torch.as_tensor(lam0, device=device, dtype=rtype)

        kinc = n1 * torch.stack([
            torch.sin(theta) * torch.cos(phi),
            torch.sin(theta) * torch.sin(phi),
            torch.cos(theta)
        ], dim=-1)

        m = torch.arange(-M, M + 1, device=device, dtype=rtype)
        kx = kinc[:, 0:1] + (2.0 * torch.pi * m[None, :]) / (k0 * Lx)
        ky0 = kinc[:, 1:2]
        kx, ky0 = self.soft_eps(kx), self.soft_eps(ky0)

        I = torch.eye(NH, dtype=ctype, device=device).expand(theta.size(0), NH, NH)
        Kx = torch.diag_embed(kx.to(ctype))
        Ky = ky0.to(ctype).unsqueeze(-1) * I

        # Kz and Q0
        Kzref = -torch.conj(torch.sqrt((er1 * ur1 + 0j) * I - Kx @ Kx - Ky @ Ky + 1e-12))
        Kztrn =  torch.conj(torch.sqrt((er2 * ur2 + 0j) * I - Kx @ Kx - Ky @ Ky + 1e-12))

        Q0 = torch.cat([
            torch.cat([Kx @ Ky, I + Ky @ Ky], dim=-1),
            torch.cat([-(I + Kx @ Kx), -Kx @ Ky], dim=-1)
        ], dim=-2)

        II = torch.eye(2 * NH, dtype=ctype, device=device).expand(theta.size(0), 2 * NH, 2 * NH)
        # ZZ = torch.zeros((theta.size(0), 2 * NH, 2 * NH), dtype=ctype, device=device)
        W0, V0 = II, -1j * Q0

        # Internal Layers SG
        batch_angle = Kx.size(0)
        nh = NH

        dz = torch.as_tensor(d_total / Nz, device=device, dtype=rtype)

        # sampling points in one period for Fourier transform
        left = torch.zeros((), device=device, dtype=rtype)
        right = left + fill_factor * Lx
        x = torch.linspace(0, Lx, self.Nx, device=device, dtype=rtype)
        dx_eff = Lx / (self.Nx - 1)
        s = self.smooth * dx_eff + 1e-12
        m = self.soft_interval(x, left, right, s)

        er_groove = n_groove**2
        er_ridge = n_ridge**2
        eps0 = er_groove + m * (er_ridge - er_groove)  # (Nx, Nz)

        # base convolution matrix: (P, P)
        ERC0 = self.convmat_1d_torch_batch(eps0[:, None].to(ctype), P)[0]
        E0 = ERC0.unsqueeze(0).expand(batch_angle, nh, nh)

        # E0_inv_Ky = torch.linalg.solve(E0, Ky)
        # E0_inv_Kx = torch.linalg.solve(E0, Kx)

        # row1_P0 = torch.cat([Kx @ E0_inv_Ky, I - Kx @ E0_inv_Kx], dim=-1)
        # row2_P0 = torch.cat([Ky @ E0_inv_Ky - I, -Ky @ E0_inv_Kx], dim=-1)
        # P0 = torch.cat([row1_P0, row2_P0], dim=-2)

        # row1_Q0 = torch.cat([Kx @ Ky, E0 - Kx @ Kx], dim=-1)
        # row2_Q0 = torch.cat([Ky @ Ky - E0, -Ky @ Kx], dim=-1)
        # Q0g = torch.cat([row1_Q0, row2_Q0], dim=-2)

        # def eig_block(P0, Q0g):
        #     OMEGA2_0 = P0 @ Q0g
        #     lam2, Wg0 = torch.linalg.eig(OMEGA2_0)
        #     Wg0 = self.fix_phase(Wg0)
        #     lam = torch.sqrt(lam2 + 1e-12j)
        #     Vg0 = Q0g @ (Wg0 * (1.0 / (lam.unsqueeze(-2) + 1e-12)))
        #     return lam, Wg0, Vg0

        # lam, Wg0, Vg0 = checkpoint(eig_block, P0, Q0g, use_reentrant=False)

        # Vg0 = Q0g @ (Wg0 * (1.0 / (lam.unsqueeze(-2) + 1e-12)))

        # aa0 = torch.linalg.solve(Wg0, W0)
        # bb0 = torch.linalg.solve(Vg0, V0)

        # A0 = aa0 + bb0
        # B0 = aa0 - bb0

        # # 不再构造 X0 对角矩阵
        # x0 = torch.exp(-lam * k0.to(ctype) * dz.to(ctype))
        # x0_col = x0.unsqueeze(-1)

        # X0A0 = x0_col * A0
        # X0B0 = x0_col * B0

        # # 合并 A0 的 solve
        # N = A0.shape[-1]

        # RHS_A0 = torch.cat([X0B0, X0A0, B0], dim=-1)
        # SOL_A0 = torch.linalg.solve(A0, RHS_A0)

        # A_inv_XB0 = SOL_A0[..., :, 0:N]
        # A_inv_XA0 = SOL_A0[..., :, N:2*N]
        # A_inv_B0  = SOL_A0[..., :, 2*N:3*N]

        # denom0 = A0 - X0B0 @ A_inv_XB0

        # rhs11 = X0B0 @ A_inv_XA0 - B0
        # rhs12 = x0_col * (A0 - B0 @ A_inv_B0)

        # RHS_denom = torch.cat([rhs11, rhs12], dim=-1)
        # SOL_denom = torch.linalg.solve(denom0, RHS_denom)

        # S11_0 = SOL_denom[..., :, 0:N]
        # S12_0 = SOL_denom[..., :, N:2*N]
        # S21_0 = S12_0
        # S22_0 = S11_0

        def full_S_matrix_block(E0, Kx, Ky, I, W0, V0):
            E0_inv_Ky = torch.linalg.solve(E0, Ky)
            E0_inv_Kx = torch.linalg.solve(E0, Kx)

            row1_P0 = torch.cat(
                [Kx @ E0_inv_Ky, I - Kx @ E0_inv_Kx],
                dim=-1
            )
            row2_P0 = torch.cat(
                [Ky @ E0_inv_Ky - I, -Ky @ E0_inv_Kx],
                dim=-1
            )
            P0 = torch.cat([row1_P0, row2_P0], dim=-2)

            row1_Q0 = torch.cat(
                [Kx @ Ky, E0 - Kx @ Kx],
                dim=-1
            )
            row2_Q0 = torch.cat(
                [Ky @ Ky - E0, -Ky @ Kx],
                dim=-1
            )
            Q0g = torch.cat([row1_Q0, row2_Q0], dim=-2)

            OMEGA2_0 = P0 @ Q0g

            lam2, Wg0 = torch.linalg.eig(OMEGA2_0)
            Wg0 = self.fix_phase(Wg0)

            lam = torch.sqrt(lam2 + 1e-12j)

            Vg0 = Q0g @ (
                Wg0 * (1.0 / (lam.unsqueeze(-2) + 1e-12))
            )

            aa0 = torch.linalg.solve(Wg0, W0)
            bb0 = torch.linalg.solve(Vg0, V0)

            A0 = aa0 + bb0
            B0 = aa0 - bb0

            x0 = torch.exp(-lam * k0.to(ctype) * dz.to(ctype))
            x0_col = x0.unsqueeze(-1)

            X0A0 = x0_col * A0
            X0B0 = x0_col * B0

            N = A0.shape[-1]

            RHS_A0 = torch.cat([X0B0, X0A0, B0], dim=-1)
            SOL_A0 = torch.linalg.solve(A0, RHS_A0)

            A_inv_XB0 = SOL_A0[..., :, 0:N]
            A_inv_XA0 = SOL_A0[..., :, N:2*N]
            A_inv_B0  = SOL_A0[..., :, 2*N:3*N]

            denom0 = A0 - X0B0 @ A_inv_XB0

            rhs11 = X0B0 @ A_inv_XA0 - B0
            rhs12 = x0_col * (A0 - B0 @ A_inv_B0)

            RHS_denom = torch.cat([rhs11, rhs12], dim=-1)
            SOL_denom = torch.linalg.solve(denom0, RHS_denom)

            S11_0 = SOL_denom[..., :, 0:N]
            S12_0 = SOL_denom[..., :, N:2*N]

            return S11_0, S12_0
        
        S11_0, S12_0 = checkpoint(full_S_matrix_block, E0, Kx, Ky, I, W0, V0, use_reentrant=False)

        S21_0 = S12_0
        S22_0 = S11_0

        mm = torch.arange(-M, M + 1, device=device, dtype=rtype)
        G = 2.0 * torch.pi / torch.as_tensor(Lx, device=device, dtype=rtype)

        # initialize global scattering matrix
        S11g = torch.zeros((batch_angle, 2 * nh, 2 * nh), dtype=ctype, device=device)
        S12g = torch.eye(2 * nh, dtype=ctype, device=device).expand(batch_angle, 2 * nh, 2 * nh)
        S21g = torch.eye(2 * nh, dtype=ctype, device=device).expand(batch_angle, 2 * nh, 2 * nh)
        S22g = torch.zeros((batch_angle, 2 * nh, 2 * nh), dtype=ctype, device=device)
        
        def build_SG_block(
            S11g, S12g, S21g, S22g,
            S11_0, S12_0, S21_0, S22_0,
            G, mm, dz, slant_angle):

            for k in range(Nz):
                x_shift_k = k * dz * torch.tan(slant_angle)
                phase_vec = torch.exp(-1j * G * mm.to(ctype) * x_shift_k.to(ctype))
                phase2 = torch.cat([phase_vec, phase_vec], dim=0)
                phaseL = torch.conj(phase2).view(1, 2 * nh, 1)
                phaseR = phase2.view(1, 1, 2 * nh)

                S11l = S11_0 * phaseL * phaseR
                S12l = S12_0 * phaseL * phaseR
                S21l = S21_0 * phaseL * phaseR
                S22l = S22_0 * phaseL * phaseR

                SG_local = {"S11": S11g, "S12": S12g, "S21": S21g, "S22": S22g}
                SL_local = {"S11": S11l, "S12": S12l, "S21": S21l, "S22": S22l}
                Sout = self.star_torch(SG_local, SL_local)
                S11g = Sout["S11"]
                S12g = Sout["S12"]
                S21g = Sout["S21"]
                S22g = Sout["S22"]

            return S11g, S12g, S21g, S22g

        S11g, S12g, S21g, S22g = checkpoint(build_SG_block, S11g, S12g, S21g, S22g, S11_0, S12_0, S21_0, S22_0, G, mm, dz, slant_angle, use_reentrant=False)
        SG = {"S11": S11g, "S12": S12g, "S21": S21g, "S22": S22g}
            
        # Boundary Connect
        def get_boundary_S(er, ur, Kz, side='ref'):
            Qi = (1.0 / ur) * torch.cat([
                torch.cat([Kx @ Ky, er * I - Kx @ Kx], dim=-1),
                torch.cat([Ky @ Ky - er * I, -Ky @ Kx], dim=-1)
            ], dim=-2)

            kz_vec = torch.diagonal(Kz, dim1=-2, dim2=-1)
            inv_lam_full = 1.0 / ((1j * kz_vec if side=='trn' else -1j * kz_vec) + 1e-12)
            inv_lam_full = inv_lam_full.repeat(1, 2).unsqueeze(-2)
            Vi = inv_lam_full * Qi

            aa, bb = II, torch.linalg.solve(V0, Vi)
            A, B = aa + bb, aa - bb
            Ainv = torch.linalg.solve(A, II)

            if side == 'ref':
                return {"S11": -Ainv @ B, "S12": 2 * Ainv, "S21": 0.5 * (A - B @ Ainv @ B), "S22": B @ Ainv}
            else:
                return {"S11": B @ Ainv, "S12": 0.5 * (A - B @ Ainv @ B), "S21": 2 * Ainv, "S22": -Ainv @ B}

        SR = get_boundary_S(er1, ur1, Kzref, 'ref')
        ST = get_boundary_S(er2, ur2, Kztrn, 'trn')

        SG = self.star_torch(SR, SG)
        SG = self.star_torch(SG, ST)

        # Source
        delta = Kx.new_zeros((theta.size(0), NH, 1))
        delta[:, NH // 2, 0] = 1.0

        n_hat = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=rtype).view(1, 3).expand(theta.size(0), 3)
        ate = torch.linalg.cross(kinc, n_hat)
        mask_zero = (theta < 1e-9).unsqueeze(-1)
        ate = torch.where(mask_zero, kinc.new_tensor([0.0, 1.0, 0.0]).expand_as(ate), ate)
        ate = ate / (torch.linalg.norm(ate, dim=-1, keepdim=True) + 1e-12)
        atm = torch.linalg.cross(ate, kinc)
        atm = atm / (torch.linalg.norm(atm, dim=-1, keepdim=True) + 1e-12)

        EP = te.unsqueeze(-1) * ate.to(ctype) + tm.unsqueeze(-1) * atm.to(ctype)

        esrc = Kx.new_zeros((theta.size(0), 2*NH, 1))
        esrc[:, :NH, 0] = EP[:, 0:1] * delta[:, :, 0]
        esrc[:, NH:, 0] = EP[:, 1:2] * delta[:, :, 0]

        csrc = esrc
        cref = SG["S11"] @ csrc
        ctrn = SG["S21"] @ csrc

        rx, ry = cref[:, :NH, 0], cref[:, NH:, 0]
        tx, ty = ctrn[:, :NH, 0], ctrn[:, NH:, 0]

        kx_diag = torch.diagonal(Kx, dim1=-2, dim2=-1)
        ky_diag = torch.diagonal(Ky, dim1=-2, dim2=-1)
        kzref_v = torch.diagonal(Kzref, dim1=-2, dim2=-1)
        kztrn_v = torch.diagonal(Kztrn, dim1=-2, dim2=-1)

        rz = -(1.0 / (kzref_v + 1e-12)) * (kx_diag * rx + ky_diag * ry)
        tz = -(1.0 / (kztrn_v + 1e-12)) * (kx_diag * tx + ky_diag * ty)

        # Build per-order k-vectors: (Nang, NH, 3) for torch.linalg.cross
        Kref_NH3 = torch.stack([kx_diag, ky_diag, kzref_v], dim=-1)  # (Nang, NH, 3)
        Ktrn_NH3 = torch.stack([kx_diag, ky_diag, kztrn_v], dim=-1)  # (Nang, NH, 3)

        n_neg = -n_hat  # (Nang, 3)
        n_pos =  n_hat  # (Nang, 3)

        # Broadcast normals to (Nang, NH, 3)
        nneg_NH3 = n_neg[:, None, :].expand_as(Kref_NH3).to(Kref_NH3.dtype)
        npos_NH3 = n_pos[:, None, :].expand_as(Ktrn_NH3).to(Ktrn_NH3.dtype)

        # ---- Reflection TE basis: teref_hat = normalize( Kref x (-n_hat) )
        teref_hat = torch.linalg.cross(Kref_NH3, nneg_NH3, dim=-1)  # (Nang, NH, 3)

        # fallback if cross is (near) zero: set to [0,1,0]
        te_fallback = teref_hat.new_tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand_as(teref_hat)
        te_norm = torch.linalg.norm(teref_hat, dim=-1, keepdim=True)  # (Nang, NH, 1)
        mask_te_zero = te_norm < 1e-9
        teref_hat = torch.where(mask_te_zero, te_fallback, teref_hat)
        teref_hat = teref_hat / (torch.linalg.norm(teref_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Reflection TM basis: tmref_hat = normalize( teref_hat x Kref )
        tmref_hat = torch.linalg.cross(teref_hat, Kref_NH3, dim=-1)
        tmref_hat = tmref_hat / (torch.linalg.norm(tmref_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Transmission TE basis: tetrn_hat = normalize( Kref x (+n_hat) )
        # (matches your numpy: cross(Kref.T, tile(n_hat)))
        tetrn_hat = torch.linalg.cross(Kref_NH3, npos_NH3, dim=-1)  # (Nang, NH, 3)

        te_norm_t = torch.linalg.norm(tetrn_hat, dim=-1, keepdim=True)
        mask_te_zero_t = te_norm_t < 1e-9
        tetrn_hat = torch.where(mask_te_zero_t, te_fallback, tetrn_hat)
        tetrn_hat = tetrn_hat / (torch.linalg.norm(tetrn_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Transmission TM basis: tmtrn_hat = normalize( tetrn_hat x Ktrn )
        tmtrn_hat = torch.linalg.cross(tetrn_hat, Ktrn_NH3, dim=-1)
        tmtrn_hat = tmtrn_hat / (torch.linalg.norm(tmtrn_hat, dim=-1, keepdim=True) + 1e-12)

        # ---- Build E vectors: (Nang, NH, 3) complex
        Eref_NH3 = torch.stack([rx, ry, rz], dim=-1)  # (Nang, NH, 3)
        Etrn_NH3 = torch.stack([tx, ty, tz], dim=-1)

        # ---- Project onto TE/TM (complex amplitudes): sum(conj(E) * e_hat)
        # (matches your numpy: E_te = sum(conj(E) * te_hat))
        E_te_ref = torch.sum(torch.conj(Eref_NH3) * teref_hat.to(dtype=Eref_NH3.dtype), dim=-1)  # (Nang, NH)
        E_tm_ref = torch.sum(torch.conj(Eref_NH3) * tmref_hat.to(dtype=Eref_NH3.dtype), dim=-1)  # (Nang, NH)
        E_te_trn = torch.sum(torch.conj(Etrn_NH3) * tetrn_hat.to(dtype=Etrn_NH3.dtype), dim=-1)  # (Nang, NH)
        E_tm_trn = torch.sum(torch.conj(Etrn_NH3) * tmtrn_hat.to(dtype=Etrn_NH3.dtype), dim=-1)  # (Nang, NH)

        return E_te_ref, E_tm_ref, E_te_trn, E_tm_trn
