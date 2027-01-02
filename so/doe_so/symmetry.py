
import torch
from torch import Tensor


def fill_quadrant_to_full(phase_q1: Tensor) -> Tensor:
    M = phase_q1.shape[0]
    if phase_q1.shape[0] != phase_q1.shape[1]:
        raise ValueError(f"Quadrant must be square, got {phase_q1.shape}")

    N_half = M if M % 2 == 0 else M - 1
    N = 2 * N_half if M % 2 == 0 else 2 * N_half + 1

    full = torch.empty(N, N, dtype=phase_q1.dtype, device=phase_q1.device)
    c = N // 2

    if N % 2 == 0:
        full[:M, :M] = phase_q1
        full[:M, M:] = torch.flip(phase_q1, dims=[1])
        full[M:, :M] = torch.flip(phase_q1, dims=[0])
        full[M:, M:] = torch.flip(torch.flip(phase_q1, dims=[0]), dims=[1])
    else:
        full[:M, :M] = phase_q1

        full[:M, c + 1:] = torch.flip(phase_q1[:, :c], dims=[1])

        full[c + 1:, :M] = torch.flip(phase_q1[:c, :], dims=[0])

        full[c + 1:, c + 1:] = torch.flip(
            torch.flip(phase_q1[:c, :c], dims=[0]), dims=[1],
        )

    return full


def accumulate_quadrant_gradient(grad_full: Tensor) -> Tensor:
    N = grad_full.shape[0]
    c = N // 2

    if N % 2 == 0:
        M = N // 2
        grad_q1 = grad_full[:M, :M].clone()
        grad_q1 += torch.flip(grad_full[:M, M:], dims=[1])
        grad_q1 += torch.flip(grad_full[M:, :M], dims=[0])
        grad_q1 += torch.flip(torch.flip(grad_full[M:, M:], dims=[0]), dims=[1])
        return grad_q1
    else:
        M = N // 2 + 1
        grad_q1 = grad_full[:M, :M].clone()

        grad_q1[:, :c] += torch.flip(grad_full[:M, c + 1:], dims=[1])

        grad_q1[:c, :] += torch.flip(grad_full[c + 1:, :M], dims=[0])

        grad_q1[:c, :c] += torch.flip(
            torch.flip(grad_full[c + 1:, c + 1:], dims=[0]), dims=[1],
        )

        return grad_q1


def symmetrize_source(source: Tensor) -> Tensor:
    s_flip0 = torch.flip(source, dims=[0])
    s_flip1 = torch.flip(source, dims=[1])
    s_flip01 = torch.flip(s_flip0, dims=[1])
    return (source + s_flip0 + s_flip1 + s_flip01) / 4.0


def wrap_phase(phase: Tensor) -> Tensor:
    return phase % (2.0 * torch.pi)
